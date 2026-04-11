module LLaMa2.Layer.FeedForward.FFNProjector
  ( ffnProjector
  ) where

import Clash.Prelude
import qualified GHC.TypeNats as TN

import LLaMa2.Types.ModelConfig
    ( ModelDimension, HiddenDimension, NumLayers, NumQueryHeads )
import LLaMa2.Numeric.Types (FixedPoint, scalePow2F)
import LLaMa2.Numeric.Quantization (RowI8E (..))
import LLaMa2.Numeric.Operations (MultiplierState, matrixMultiplierStateMachine)
import LLaMa2.Layer.FeedForward.Activation (sigmoidLinearUnit)
import LLaMa2.Memory.DualPortRAM (trueDualPortRam)

import qualified LLaMa2.Memory.AXI.Slave  as Slave
import qualified LLaMa2.Memory.AXI.Master as Master
import qualified LLaMa2.Memory.AXI.Arbiter as ARB

import qualified LLaMa2.Layer.Attention.WeightLoader as LOADER
import qualified LLaMa2.Layer.Attention.QueryHeadProjector.OutputTransactionController as OTC
import qualified LLaMa2.Layer.Attention.QueryHeadProjector.InputTransactionController  as ITC
import qualified LLaMa2.Layer.Attention.QueryHeadProjector.RowScheduler                as RS

--------------------------------------------------------------------------------
-- FFN intermediate BRAM address types
--
-- The main ffnBramAC covers:
--   Slot A [0 .. HiddenDim-1]                        : w1 (gate) results
--   Slot C [HiddenDim .. HiddenDim+ModelDim-1]       : w2 (down) results
--
-- Slot B (SiLU(gate)*up products, W2 column input) is stored in FFNLanes
-- separate blockRams (one per bank), each of depth SlotBBankDepth.
-- This allows FFNLanes elements to be read per cycle during W2 (FPDown).
--
-- The xHat BRAM (W1/W3 column input, ModelDimension elements) is likewise
-- split into FFNLanes banks, each of depth XHatBankDepth, giving FFNLanes
-- elements per cycle during W1 (FPGate) and W3 (FPUp).
--
-- Result: all three phases (W1, W3, W2) process FFNLanes columns per cycle
-- instead of 1, giving ~FFNLanes× speedup on the FFN bottleneck.
--------------------------------------------------------------------------------

-- | Number of parallel BRAM banks / accumulator lanes for all FFN column reads.
type FFNLanes       = 4

-- | Bank depths (column vector divided across FFNLanes banks).
-- Requires HiddenDimension and ModelDimension to be divisible by FFNLanes.
type XHatBankDepth  = ModelDimension  `TN.Div` FFNLanes
type SlotBBankDepth = HiddenDimension `TN.Div` FFNLanes

-- | Main BRAM covering only slot A (gate results) and slot C (W2 results).
type FFNBramDepth = HiddenDimension TN.+ ModelDimension
type FFNBramAddr  = Index FFNBramDepth

ffnSlotCBase :: FFNBramAddr
ffnSlotCBase = natToNum @HiddenDimension

--------------------------------------------------------------------------------
-- FFN Phase FSM
--------------------------------------------------------------------------------

data FFNProjState = FPIdle | FPGate | FPUp | FPDown | FPDone
  deriving (Show, Eq, Generic, NFDataX)

--------------------------------------------------------------------------------
-- Row request pulse helper
--------------------------------------------------------------------------------

mkRowReqPulse :: forall dom numRows.
  ( HiddenClockResetEnable dom, KnownNat numRows )
  => Signal dom (Unsigned 32)
  -> Signal dom Bool              -- ^ rcFetchReq from RowComputeUnit
  -> Signal dom Bool              -- ^ weightReady
  -> Signal dom (Index numRows)   -- ^ effectiveRowIndex
  -> Signal dom Bool
mkRowReqPulse _cycleCounter fetchReq weightReady effRowIdx = pulse
  where
    loaderBecameIdle = weightReady .&&. (not <$> register False weightReady)
    reqValidGated    = fetchReq .&&. weightReady
    prevReqValid     = register False $ mux loaderBecameIdle (pure False) reqValidGated
    reqRise          = reqValidGated .&&. (not <$> prevReqValid)
    prevRowIdx       = register (0 :: Index numRows) effRowIdx
    rowIdxChanged    = effRowIdx ./=. prevRowIdx
    pulse            = reqRise .||. (reqValidGated .&&. rowIdxChanged)

--------------------------------------------------------------------------------
-- ffnProjector
--
-- DRAM-backed FFN with BRAM-backed intermediate storage.
-- Sequential phases:
--   FPGate: W1 (gate)   — HiddenDimension rows × ModelDimension cols
--           Column (xHat) read FFNLanes elements/cycle from xHat banks.
--   FPUp:   W3 (up)     — HiddenDimension rows × ModelDimension cols
--           Column (xHat) read FFNLanes elements/cycle; SiLU(gate)*up to slot B banks.
--   FPDown: W2 (down)   — ModelDimension rows × HiddenDimension cols
--           Column (slot B) read FFNLanes elements/cycle from slot B banks.
--           Results written to slot C element-by-element.
--------------------------------------------------------------------------------

ffnProjector :: forall dom.
  ( HiddenClockResetEnable dom
  , KnownNat XHatBankDepth
  , KnownNat SlotBBankDepth
  )
  => Signal dom (Unsigned 32)
  -> Slave.AxiSlaveIn dom
  -> Signal dom (Index NumLayers)
  -> Signal dom Bool                                         -- ^ validIn
  -> Signal dom Bool                                         -- ^ readyIn
  -> Signal dom (Maybe (Index ModelDimension, FixedPoint))   -- ^ xHatWrite (from rmsNormSeq)
  -> Signal dom (Index ModelDimension)                       -- ^ ffnCRdAddr: slot C read addr (from caller)
  -> ( Master.AxiMasterOut dom
     , Signal dom FixedPoint                      -- ^ FFN BRAM read data (slot C, for residual FSM)
     , Signal dom Bool                            -- ^ validOut
     , Signal dom Bool                            -- ^ readyOut
     )
ffnProjector cycleCounter dramSlaveIn layerIdx validIn readyIn xHatWrite ffnCRdAddr =
  (axiMasterOut, ffnBramRdData, validOut, readyOut)
 where
  headIdx = 0 :: Index NumQueryHeads

  -------------------------------------------------------------------------
  -- 3-master AXI sub-arbiter: slot 0 = W1, slot 1 = W3, slot 2 = W2
  -------------------------------------------------------------------------
  (axiMasterOut, perPhaseSlaves) =
    ARB.axiArbiterWithRouting dramSlaveIn
      (w1AxiMaster :> w3AxiMaster :> w2AxiMaster :> Nil)

  w1Slave = perPhaseSlaves !! (0 :: Index 3)
  w3Slave = perPhaseSlaves !! (1 :: Index 3)
  w2Slave = perPhaseSlaves !! (2 :: Index 3)

  -------------------------------------------------------------------------
  -- Phase FSM
  -------------------------------------------------------------------------
  fpState :: Signal dom FFNProjState
  fpState = register FPIdle fpNextState

  fpNextState :: Signal dom FFNProjState
  fpNextState =
    mux acceptInput                                           (pure FPGate)
    $ mux (fpState .==. pure FPGate .&&. w1OutputValid)      (pure FPUp)
    $ mux (fpState .==. pure FPUp   .&&. w3OutputValid)      (pure FPDown)
    $ mux (fpState .==. pure FPDown .&&. w2OutputValid)      (pure FPDone)
    $ mux (fpState .==. pure FPDone .&&. readyIn)            (pure FPIdle)
      fpState

  acceptInput = fpState .==. pure FPIdle .&&. validIn .&&. w1WeightReady

  -------------------------------------------------------------------------
  -- xHat BRAM banks (FFNLanes banks, depth XHatBankDepth each)
  --
  -- Write: xHatWrite streams element i → bank (i mod FFNLanes) at addr (i div FFNLanes)
  -- Read:  FFNLanes elements per cycle at shared address xHatBankAddr
  --        (driven by active phase: W1 during FPGate, W3 during FPUp)
  -------------------------------------------------------------------------
  xHatBankAddr :: Signal dom (Index XHatBankDepth)
  xHatBankAddr =
    mux (fpState .==. pure FPGate) w1XHatBankAddr $
    mux (fpState .==. pure FPUp)   w3XHatBankAddr $
    pure 0

  xHatBankRdData :: Vec FFNLanes (Signal dom FixedPoint)
  xHatBankRdData = imap (\(k :: Index FFNLanes) _ ->
      blockRam (repeat 0 :: Vec XHatBankDepth FixedPoint)
               xHatBankAddr
               ((\mw -> case mw of
                   Just (i, v)
                     | fromEnum i `mod` natToNum @FFNLanes == fromEnum k ->
                         Just (toEnum (fromEnum i `div` natToNum @FFNLanes), v)
                   _ -> Nothing) <$> xHatWrite)
    ) (repeat ())

  -------------------------------------------------------------------------
  -- Slot B BRAM banks (FFNLanes banks, depth SlotBBankDepth each)
  --
  -- Write: SiLU(gate[i]) * up[i] during FPUp (w3WriteEnabled)
  --        element i → bank (i mod FFNLanes) at addr (i div FFNLanes)
  -- Read:  FFNLanes elements per cycle at address w2SlotBBankAddr during FPDown
  -------------------------------------------------------------------------
  slotBBankRdData :: Vec FFNLanes (Signal dom FixedPoint)
  slotBBankRdData = imap (\(k :: Index FFNLanes) _ ->
      blockRam (repeat 0 :: Vec SlotBBankDepth FixedPoint)
               w2SlotBBankAddr
               (mux w3WriteEnabled
                  ((\idx silu ->
                      if fromEnum idx `mod` natToNum @FFNLanes == fromEnum k
                      then Just (toEnum (fromEnum idx `div` natToNum @FFNLanes), silu)
                      else Nothing)
                   <$> w3RowIdxLatch
                   <*> w3SiluResult)
                  (pure Nothing))
    ) (repeat ())

  -------------------------------------------------------------------------
  -- Main ffnBramAC: slot A (gate results) + slot C (W2 results)
  --   Port A: read (slot A during FPUp for SiLU; slot C during FPDone)
  --   Port B: write (slot A by W1; slot C by W2)
  -------------------------------------------------------------------------
  ffnBramRdData :: Signal dom FixedPoint
  ffnBramRdData = fst $ trueDualPortRam
    ffnAcBramRdAddr
    (pure Nothing)
    ffnAcBramWrAddr
    ffnAcBramWriteOp

  ffnAcBramRdAddr :: Signal dom FFNBramAddr
  ffnAcBramRdAddr =
    mux (fpState .==. pure FPDone)
      ((ffnSlotCBase +) . fromIntegral <$> ffnCRdAddr)
    $ fromIntegral <$> w3RowIndex    -- slot A during FPGate/FPUp (gate for SiLU)

  ffnAcBramWriteOp :: Signal dom (Maybe (FFNBramAddr, FixedPoint))
  ffnAcBramWriteOp =
    mux w1RowDone w1BramWriteOp $
    w2BramWriteOp

  ffnAcBramWrAddr :: Signal dom FFNBramAddr
  ffnAcBramWrAddr = maybe 0 fst <$> ffnAcBramWriteOp

  -------------------------------------------------------------------------
  -- W1 (Gate) Phase — HiddenDimension rows × ModelDimension cols
  -- FFNLanes columns processed per cycle from xHat banks.
  -------------------------------------------------------------------------
  w1RowIndex :: Signal dom (Index HiddenDimension)
  w1RowIndex = register 0 (RS.rsNextRowIndex w1RS)

  w1RS = RS.rowScheduler RS.RowSchedulerIn
    { RS.rsRowDone       = w1RowDone
    , RS.rsOutputValid   = w1OutputValid
    , RS.rsConsumeSignal = w1ConsumeSignal
    , RS.rsCurrentIndex  = w1RowIndex
    }

  w1EffRow :: Signal dom (Index HiddenDimension)
  w1EffRow = mux (w1OutputValid .&&. w1ConsumeSignal) (pure 0) w1RowIndex

  w1InputTxn = ITC.inputTransactionController cycleCounter headIdx
    ITC.InputTransactionIn
      { ITC.itcInputValid      = fpState .==. pure FPGate
      , ITC.itcOutputValid     = w1OutputValid
      , ITC.itcDownStreamReady = pure True
      , ITC.itcConsumeSignal   = w1ConsumeSignal
      }

  w1OutputTxn = OTC.outputTransactionController cycleCounter headIdx
    OTC.OutputTransactionIn
      { OTC.otcAllDone       = w1AllDone
      , OTC.otcConsumeSignal = w1ConsumeSignal
      }

  w1OutputValid   = OTC.otcOutputValid w1OutputTxn
  w1ConsumeSignal = w1OutputValid

  w1ReqPulse = mkRowReqPulse cycleCounter w1FetchReq w1WeightReady w1EffRow

  (w1AxiMaster, w1Lo, w1WeightValidRaw, w1WeightReadyRaw) =
    LOADER.w1WeightLoader cycleCounter w1Slave layerIdx
      w1EffRow w1ReqPulse (pure True) w1RowDone

  w1WeightValid = w1WeightValidRaw
  w1WeightReady = w1WeightReadyRaw

  w1JustConsumed = register False w1ConsumeSignal
  w1EffInput = ITC.itcLatchedValid w1InputTxn
    .&&. (not <$> w1OutputValid)
    .&&. (not <$> w1JustConsumed)

  -- FSM (same interface as before; rowDone fed back for state transitions)
  (_w1MachState :: Signal dom MultiplierState, w1FetchReq, w1RowReset, w1RowEnable, w1AllDone, _w1IdleReady) =
    matrixMultiplierStateMachine
      w1EffInput w1WeightValid (pure True) w1RowDone w1RowIndex

  -- Bank counter: Index XHatBankDepth (0 .. ModelDimension/FFNLanes - 1)
  w1BankCtr :: Signal dom (Index XHatBankDepth)
  w1BankCtr = register 0 $
    mux w1RowReset  (pure 0) $
    mux w1RowEnable (satSucc SatBound <$> w1BankCtr) $
    w1BankCtr

  -- Pre-fetch address: issued 1 cycle ahead so bank data arrives on time
  w1XHatBankAddr :: Signal dom (Index XHatBankDepth)
  w1XHatBankAddr = mux w1RowReset (pure 0) (satSucc SatBound <$> w1BankCtr)

  -- FFNLanes-wide lane products: lane l reads mantissa[ctr*FFNLanes+l] * xHat[bank l]
  w1LaneSum :: Signal dom FixedPoint
  w1LaneSum = foldl1 (liftA2 (+)) $
    imap (\(lane :: Index FFNLanes) _ ->
        (fromIntegral <$>
          ((\row ctr -> rowMantissas row !!
              (toEnum (fromEnum ctr * natToNum @FFNLanes + fromEnum lane) :: Index ModelDimension))
           <$> (LOADER.dramRowOut w1Lo) <*> w1BankCtr))
        * (xHatBankRdData !! lane)
      ) (repeat ())

  w1Acc :: Signal dom FixedPoint
  w1Acc = register 0 $
    mux w1RowReset (pure 0) $
    mux (w1RowEnable .&&. (not <$> w1RowDone)) (w1Acc + w1LaneSum) $
    w1Acc

  w1LastElemFlag :: Signal dom Bool
  w1LastElemFlag = (w1BankCtr .==. pure maxBound) .&&. w1RowEnable

  w1RowDoneRaw :: Signal dom Bool
  w1RowDoneRaw = w1LastElemFlag .&&. (not <$> register False w1LastElemFlag)

  w1RowDone :: Signal dom Bool
  w1RowDone = register False w1RowDoneRaw

  w1SerialResult :: Signal dom FixedPoint
  w1SerialResult = scalePow2F <$> (rowExponent <$> LOADER.dramRowOut w1Lo) <*> w1Acc

  -- Write each completed W1 row result to ffnBramAC slot A.
  w1BramWriteOp :: Signal dom (Maybe (FFNBramAddr, FixedPoint))
  w1BramWriteOp = mux w1RowDone
    (Just <$> ((,) <$> (fromIntegral <$> w1RowIndex) <*> w1SerialResult))
    (pure Nothing)

  -------------------------------------------------------------------------
  -- W3 (Up) Phase — HiddenDimension rows × ModelDimension cols
  -- FFNLanes columns processed per cycle from xHat banks.
  -------------------------------------------------------------------------
  w3RowIndex :: Signal dom (Index HiddenDimension)
  w3RowIndex = register 0 (RS.rsNextRowIndex w3RS)

  w3RS = RS.rowScheduler RS.RowSchedulerIn
    { RS.rsRowDone       = w3RowDone
    , RS.rsOutputValid   = w3OutputValid
    , RS.rsConsumeSignal = w3ConsumeSignal
    , RS.rsCurrentIndex  = w3RowIndex
    }

  w3EffRow :: Signal dom (Index HiddenDimension)
  w3EffRow = mux (w3OutputValid .&&. w3ConsumeSignal) (pure 0) w3RowIndex

  w3InputTxn = ITC.inputTransactionController cycleCounter headIdx
    ITC.InputTransactionIn
      { ITC.itcInputValid      = fpState .==. pure FPUp
      , ITC.itcOutputValid     = w3OutputValid
      , ITC.itcDownStreamReady = pure True
      , ITC.itcConsumeSignal   = w3ConsumeSignal
      }
first
  w3OutputTxn = OTC.outputTransactionController cycleCounter headIdx
    OTC.OutputTransactionIn
      { OTC.otcAllDone       = w3AllDone
      , OTC.otcConsumeSignal = w3ConsumeSignal
      }

  w3OutputValid   = OTC.otcOutputValid w3OutputTxn
  w3ConsumeSignal = w3OutputValid

  w3ReqPulse = mkRowReqPulse cycleCounter w3FetchReq w3WeightReady w3EffRow

  (w3AxiMaster, w3Lo, w3WeightValidRaw, w3WeightReadyRaw) =
    LOADER.w3WeightLoader cycleCounter w3Slave layerIdx
      w3EffRow w3ReqPulse (pure True) w3RowDone

  w3WeightValid = w3WeightValidRaw
  w3WeightReady = w3WeightReadyRaw

  w3JustConsumed = register False w3ConsumeSignal
  w3EffInput = ITC.itcLatchedValid w3InputTxn
    .&&. (not <$> w3OutputValid)
    .&&. (not <$> w3JustConsumed)

  (_w3MachState :: Signal dom MultiplierState, w3FetchReq, w3RowReset, w3RowEnable, w3AllDone, _w3IdleReady) =
    matrixMultiplierStateMachine
      w3EffInput w3WeightValid (pure True) w3RowDone w3RowIndex

  w3BankCtr :: Signal dom (Index XHatBankDepth)
  w3BankCtr = register 0 $
    mux w3RowReset  (pure 0) $
    mux w3RowEnable (satSucc SatBound <$> w3BankCtr) $
    w3BankCtr

  w3XHatBankAddr :: Signal dom (Index XHatBankDepth)
  w3XHatBankAddr = mux w3RowReset (pure 0) (satSucc SatBound <$> w3BankCtr)

  w3LaneSum :: Signal dom FixedPoint
  w3LaneSum = foldl1 (liftA2 (+)) $
    imap (\(lane :: Index FFNLanes) _ ->
        (fromIntegral <$>
          ((\row ctr -> rowMantissas row !!
              (toEnum (fromEnum ctr * natToNum @FFNLanes + fromEnum lane) :: Index ModelDimension))
           <$> (LOADER.dramRowOut w3Lo) <*> w3BankCtr))
        * (xHatBankRdData !! lane)
      ) (repeat ())

  w3Acc :: Signal dom FixedPoint
  w3Acc = register 0 $
    mux w3RowReset (pure 0) $
    mux (w3RowEnable .&&. (not <$> w3RowDone)) (w3Acc + w3LaneSum) $
    w3Acc

  w3LastElemFlag :: Signal dom Bool
  w3LastElemFlag = (w3BankCtr .==. pure maxBound) .&&. w3RowEnable

  w3RowDoneRaw :: Signal dom Bool
  w3RowDoneRaw = w3LastElemFlag .&&. (not <$> register False w3LastElemFlag)

  w3RowDone :: Signal dom Bool
  w3RowDone = register False w3RowDoneRaw

  w3SerialResult :: Signal dom FixedPoint
  w3SerialResult = scalePow2F <$> (rowExponent <$> LOADER.dramRowOut w3Lo) <*> w3Acc

  -- Latch W3 result and row index for 1-cycle ffnBramAC read latency.
  -- At w3RowDone cycle T: ffnAcBramRdAddr = w3RowIndex → slot A data arrives T+1.
  w3ResultLatch :: Signal dom FixedPoint
  w3ResultLatch = regEn 0 w3RowDone w3SerialResult

  w3RowIdxLatch :: Signal dom (Index HiddenDimension)
  w3RowIdxLatch = regEn 0 w3RowDone w3RowIndex

  -- 1-cycle delay: gate[i] = ffnBramRdData arrives the cycle after w3RowDone.
  w3WriteEnabled :: Signal dom Bool
  w3WriteEnabled = register False w3RowDone

  -- SiLU(gate[i]) * up[i], written to slot B banks
  w3SiluResult :: Signal dom FixedPoint
  w3SiluResult = (*) <$> (sigmoidLinearUnit <$> ffnBramRdData) <*> w3ResultLatch

  -------------------------------------------------------------------------
  -- W2 (Down) Phase — ModelDimension rows × HiddenDimension cols
  -- FFNLanes columns processed per cycle from slot B banks.
  -------------------------------------------------------------------------
  w2RowIndex :: Signal dom (Index ModelDimension)
  w2RowIndex = register 0 (RS.rsNextRowIndex w2RS)

  w2RS = RS.rowScheduler RS.RowSchedulerIn
    { RS.rsRowDone       = w2RowDone
    , RS.rsOutputValid   = w2OutputValid
    , RS.rsConsumeSignal = w2ConsumeSignal
    , RS.rsCurrentIndex  = w2RowIndex
    }

  w2EffRow :: Signal dom (Index ModelDimension)
  w2EffRow = mux (w2OutputValid .&&. w2ConsumeSignal) (pure 0) w2RowIndex

  w2InputTxn = ITC.inputTransactionController cycleCounter headIdx
    ITC.InputTransactionIn
      { ITC.itcInputValid      = fpState .==. pure FPDown
      , ITC.itcOutputValid     = w2OutputValid
      , ITC.itcDownStreamReady = readyIn
      , ITC.itcConsumeSignal   = w2ConsumeSignal
      }

  w2OutputTxn = OTC.outputTransactionController cycleCounter headIdx
    OTC.OutputTransactionIn
      { OTC.otcAllDone       = w2AllDone
      , OTC.otcConsumeSignal = w2ConsumeSignal
      }

  w2OutputValid   = OTC.otcOutputValid w2OutputTxn
  w2ConsumeSignal = w2OutputValid

  w2ReqPulse = mkRowReqPulse cycleCounter w2FetchReq w2WeightReady w2EffRow

  (w2AxiMaster, w2Lo, w2WeightValidRaw, w2WeightReadyRaw) =
    LOADER.w2WeightLoader cycleCounter w2Slave layerIdx
      w2EffRow w2ReqPulse (pure True) w2RowDone

  w2WeightValid = w2WeightValidRaw
  w2WeightReady = w2WeightReadyRaw

  w2JustConsumed = register False w2ConsumeSignal
  w2EffInput = ITC.itcLatchedValid w2InputTxn
    .&&. (not <$> w2OutputValid)
    .&&. (not <$> w2JustConsumed)

  (_w2MachState :: Signal dom MultiplierState, w2FetchReq, w2RowReset, w2RowEnable, w2AllDone, _w2IdleReady) =
    matrixMultiplierStateMachine
      w2EffInput w2WeightValid (pure True) w2RowDone w2RowIndex

  -- Bank counter: Index SlotBBankDepth (0 .. HiddenDimension/FFNLanes - 1)
  w2CompCounter :: Signal dom (Index SlotBBankDepth)
  w2CompCounter = register 0 $
    mux w2RowReset  (pure 0) $
    mux w2RowEnable (satSucc SatBound <$> w2CompCounter) $
    w2CompCounter

  -- Pre-fetch address for slot B banks
  w2SlotBBankAddr :: Signal dom (Index SlotBBankDepth)
  w2SlotBBankAddr = mux w2RowReset (pure 0) (satSucc SatBound <$> w2CompCounter)

  w2WeightRow :: Signal dom (RowI8E HiddenDimension)
  w2WeightRow = LOADER.dramRowOut w2Lo

  w2LaneSum :: Signal dom FixedPoint
  w2LaneSum = foldl1 (liftA2 (+)) $
    imap (\(lane :: Index FFNLanes) _ ->
        (fromIntegral <$>
          ((\row ctr -> rowMantissas row !!
              (toEnum (fromEnum ctr * natToNum @FFNLanes + fromEnum lane) :: Index HiddenDimension))
           <$> w2WeightRow <*> w2CompCounter))
        * (slotBBankRdData !! lane)
      ) (repeat ())

  w2Acc :: Signal dom FixedPoint
  w2Acc = register 0 $
    mux w2RowReset (pure 0) $
    mux (w2RowEnable .&&. (not <$> w2RowDone)) (w2Acc + w2LaneSum) $
    w2Acc

  w2LastElemFlag :: Signal dom Bool
  w2LastElemFlag = (w2CompCounter .==. pure maxBound) .&&. w2RowEnable

  w2RowDoneRaw :: Signal dom Bool
  w2RowDoneRaw = w2LastElemFlag .&&. (not <$> register False w2LastElemFlag)

  w2RowDone :: Signal dom Bool
  w2RowDone = register False w2RowDoneRaw

  w2SerialResult :: Signal dom FixedPoint
  w2SerialResult = scalePow2F <$> (rowExponent <$> w2WeightRow) <*> w2Acc

  w2BramWriteOp :: Signal dom (Maybe (FFNBramAddr, FixedPoint))
  w2BramWriteOp = mux w2RowDone
    (Just <$> ((,) <$> ((ffnSlotCBase +) . fromIntegral <$> w2RowIndex) <*> w2SerialResult))
    (pure Nothing)

  -------------------------------------------------------------------------
  -- Top-level handshaking
  -------------------------------------------------------------------------
  validOut = fpState .==. pure FPDone
  readyOut = (fpState .==. pure FPIdle) .&&. w1WeightReady
