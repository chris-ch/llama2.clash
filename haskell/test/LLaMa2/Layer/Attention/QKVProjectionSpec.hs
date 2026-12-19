module LLaMa2.Layer.Attention.QKVProjectionSpec (spec) where

import Clash.Prelude
import qualified Prelude as P
import qualified Clash.Signal as CS
import qualified LLaMa2.Memory.AXI.Master as Master
import qualified LLaMa2.Memory.AXI.Slave as Slave
import LLaMa2.Memory.AXI.Types
import LLaMa2.Numeric.Quantization (MatI8E, RowI8E (..))
import LLaMa2.Numeric.Types (FixedPoint)
import LLaMa2.Types.ModelConfig
import qualified Simulation.Parameters as PARAM
import Test.Hspec
import qualified Simulation.DRAMBackedAxiSlave as DRAMSlave
import Data.Maybe (catMaybes, isNothing, isJust)
import qualified LLaMa2.Memory.WeightsLayout as Layout
import LLaMa2.Layer.Attention.QueryHeadProjector (queryHeadProjector)

-- Read-only AXI stub that returns all beats in 'payload' per AR.
-- - ARREADY always True
-- - First RVALID appears 2 cycles after ARVALID rises
-- - RVALID stays high for each beat; RLAST high on final beat
-- - Ignores RREADY (push model), which is fine for these unit tests
createMockDRAMBurstL
  :: [BitVector 512]          -- ^ payload beats to emit per AR
  -> Signal System Bool       -- ^ ARVALID from the master
  -> Slave.AxiSlaveIn System
createMockDRAMBurstL payload arvalidSig =
  Slave.AxiSlaveIn
    { arready = pure True
    , rvalid  = isActive
    , rdata   = rData
    , awready = pure False
    , wready  = pure False
    , bvalid  = pure False
    , bdata   = pure (AxiB 0 0)
    }
 where
  lastIx :: Int
  lastIx = P.length payload P.- 1

  -- Start a burst 2 cycles after ARVALID (simple fixed latency)
  start :: Signal System Bool
  start = exposeClockResetEnable
            (register False (register False arvalidSig))
            CS.systemClockGen CS.resetGen CS.enableGen

  -- Current beat index: Nothing=idle; Just i = serving beat i
  idxS :: Signal System (Maybe Int)
  idxS = exposeClockResetEnable (register Nothing nextIdx)
          CS.systemClockGen CS.resetGen CS.enableGen

  nextIdx :: Signal System (Maybe Int)
  nextIdx =
    let idleToStart = mux start (pure (Just 0)) (pure Nothing)
    in  mux (fmap isNothing idxS)
            idleToStart
        -- serving: advance until last beat, then go idle
        ( (\case
              Just i
                | i >= lastIx -> Nothing
                | otherwise -> Just (i + 1)
              Nothing -> Nothing
          ) <$> idxS )

  isActive :: Signal System Bool
  isActive = isJust <$> idxS

  rData :: Signal System AxiR
  rData =
    (\case
        Just i
          -> let
              dat = payload P.!! i
              last' = i == lastIx
            in AxiR dat 0 last' 0
        Nothing -> AxiR 0 0 False 0
    ) <$> idxS

-- Convenience: build a correct payload for a given RowI8E using the same packer as production
createMockDRAMForRow
  :: RowI8E ModelDimension
  -> Signal System Bool
  -> Slave.AxiSlaveIn System
createMockDRAMForRow row arvalidSig =
  let wordsL = Layout.multiWordRowPacker @ModelDimension row  -- [BitVector 512], length = WordsPerRow ModelDimension
  in  createMockDRAMBurstL wordsL arvalidSig

-- Create test parameters with specific weight pattern
createTestParams :: MatI8E HeadDimension ModelDimension -> PARAM.DecoderParameters
createTestParams testMatrix =
  PARAM.DecoderParameters
    { PARAM.modelEmbedding =
        PARAM.EmbeddingComponentQ
          { PARAM.vocabularyQ = repeat testRow0 :: MatI8E VocabularySize ModelDimension,
            PARAM.rmsFinalWeightF = repeat 1.0 :: Vec ModelDimension FixedPoint
          },
      PARAM.modelLayers = repeat layerParams,
      PARAM.rotaryEncoding = mockRotary  -- Global rotary
    }
  where
    testRow0 = head testMatrix

    -- Global rotary (stored once)
    mockRotary =
      PARAM.RotaryEncodingComponentF
        { PARAM.freqCosF = repeat (repeat 1.0),
          PARAM.freqSinF = repeat (repeat 0.0)
        }

    -- Q heads (8 heads, each with just Q matrix)
    mockQHeadParams =
      PARAM.QueryHeadComponentQ
        { PARAM.qMatrix = testMatrix
        }

    -- KV heads (4 heads, each with K and V matrices)
    mockKVHeadParams =
      PARAM.KeyValueHeadComponentQ
        { PARAM.kMatrix = testMatrix,
          PARAM.vMatrix = testMatrix
        }

    testRow' = RowI8E {rowMantissas = repeat 1, rowExponent = 0} :: RowI8E HeadDimension
    testWOMatrix = repeat testRow' :: MatI8E ModelDimension HeadDimension

    mhaParams =
      PARAM.MultiHeadAttentionComponentQ
        { PARAM.qHeads = repeat mockQHeadParams,    -- 8 Q heads
          PARAM.kvHeads = repeat mockKVHeadParams,  -- 4 KV heads
          PARAM.mWoQ = repeat testWOMatrix,
          PARAM.rmsAttF = repeat 1.0 :< 0
        }

    ffnW1 = repeat testRow0 :: MatI8E HiddenDimension ModelDimension
    ffnW2 = repeat RowI8E {rowMantissas = repeat 1, rowExponent = 0} :: MatI8E ModelDimension HiddenDimension
    ffnW3 = repeat testRow0 :: MatI8E HiddenDimension ModelDimension

    ffnParams =
      PARAM.FeedForwardNetworkComponentQ
        { PARAM.fW1Q = ffnW1,
          PARAM.fW2Q = ffnW2,
          PARAM.fW3Q = ffnW3,
          PARAM.fRMSFfnF = repeat 1.0 :< 0
        }

    layerParams =
      PARAM.TransformerLayerComponent
        { PARAM.multiHeadAttention = mhaParams,
          PARAM.feedforwardNetwork = ffnParams
        }

spec :: Spec
spec = do
  describe "queryHeadProjector - DRAM vs Hardcoded Comparison" $ do
    context "when DRAM matches hardcoded params" $ do
      let maxCycles = 1000
          headIdx = 0 :: Index NumQueryHeads

          -- Hardcoded params: mantissa=1, exp=0
          testRow = RowI8E {rowMantissas = repeat 1, rowExponent = 0} :: RowI8E ModelDimension
          testMatrix = repeat testRow
          paramsWL = createTestParams testMatrix

          inputVec = repeat 1.0 :: Vec ModelDimension FixedPoint
          validIn = fromList ([False, True] P.++ P.replicate (maxCycles - 2) False) :: Signal System Bool
          downStreamReady = pure True :: Signal System Bool
          -- Identity rotation: cos=1, sin=0 (matches mockRotary in createTestParams)
          cosVec = pure (repeat 1.0) :: Signal System (Vec RotaryPositionalEmbeddingDimension FixedPoint)
          sinVec = pure (repeat 0.0) :: Signal System (Vec RotaryPositionalEmbeddingDimension FixedPoint)
          input = pure inputVec :: Signal System (Vec ModelDimension FixedPoint)

          (masterOut, qWrite, validOut, _readyOut) =
            exposeClockResetEnable
              ( queryHeadProjector
                  (pure 0)
                  (createMockDRAMForRow testRow arvalidSignal)
                  (pure 4)
                  headIdx
                  validIn
                  downStreamReady
                  (pure False)   -- consumeSignal: never consume; we only check the Q writes
                  cosVec
                  sinVec
                  input
              )
              CS.systemClockGen
              CS.resetGen
              CS.enableGen

          arvalidSignal = Master.arvalid masterOut

      it "writes each row exactly once, in order, then raises outputValid" $ do
        let writes = catMaybes (sampleN maxCycles qWrite)
        P.map P.fst writes `shouldBe` [minBound .. maxBound]
        P.last (sampleN maxCycles validOut) `shouldBe` True

    it "restarts from row 0 after the output is consumed" $ do
      let maxCycles = 1000
          row0 = RowI8E {rowMantissas = repeat 1, rowExponent = 0}
          params = createTestParams (repeat row0)

          stubSlaveIn = exposeClockResetEnable
            (DRAMSlave.createDRAMBackedAxiSlave (pure 0) params masterOut)
            CS.systemClockGen CS.resetGen CS.enableGen

          -- Consume each result with a one-cycle pulse, then submit the next input.
          (validIn, consume) = exposeClockResetEnable
            ( let consumeS = register False (isRising False validOut)
                  restart  = register False (register False consumeS)
               in (fromList ([False, True] P.++ P.repeat False) .||. restart, consumeS) )
            CS.systemClockGen CS.resetGen CS.enableGen

          (masterOut, qWrite, validOut, _) = exposeClockResetEnable
              (queryHeadProjector (pure 0) stubSlaveIn 0 0 validIn (pure True) consume
                (pure (repeat 1.0) :: Signal System (Vec RotaryPositionalEmbeddingDimension FixedPoint))
                (pure (repeat 0.0) :: Signal System (Vec RotaryPositionalEmbeddingDimension FixedPoint))
                (pure (repeat 1.0)))
              CS.systemClockGen CS.resetGen CS.enableGen

          allRows = [minBound .. maxBound] :: [Index HeadDimension]
          addresses = P.map P.fst (catMaybes (sampleN maxCycles qWrite))

      P.take (2 P.* P.length allRows) addresses `shouldBe` allRows P.++ allRows
