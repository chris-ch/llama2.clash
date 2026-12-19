module LLaMa2.Decoder.LayerRunner (
  activeLayerProcessor, LayerOutputs(..), layerRunnerTop
) where

import Clash.Prelude
import LLaMa2.Types.LayerData (ActivationBramAddr)
import LLaMa2.Types.ModelConfig (NumLayers, NumKeyValueHeads, SequenceLength, HeadDimension)
import qualified LLaMa2.Layer.TransformerLayer as TransformerLayer (transformerLayer)
import LLaMa2.Numeric.Types (FixedPoint)
import qualified LLaMa2.Memory.AXI.Slave as Slave
import qualified LLaMa2.Memory.AXI.Master as Master
import LLaMa2.Memory.WeightsLayout (WordsPerFPVec)

data LayerOutputs dom = LayerOutputs
  { axiMasterOut    :: Master.AxiMasterOut dom
  , kvAxiMasterOuts :: Vec NumKeyValueHeads (Master.AxiMasterOut dom)
  , layerDone       :: Signal dom Bool   -- ^ copy phase complete (slot 3→0 done)
  , readyOut        :: Signal dom Bool   -- ^ layer is idle, ready for new validIn
  , bramRdDataOut   :: Signal dom FixedPoint -- ^ activation BRAM read data (1-cycle latency)
  , ffnOut0         :: Signal dom FixedPoint -- ^ debug: slot3[0] captured during copy phase
  }

{-# NOINLINE activeLayerProcessor #-}
activeLayerProcessor :: forall dom.
  ( HiddenClockResetEnable dom
  , KnownNat (WordsPerFPVec HeadDimension)
  )
  => Signal dom (Unsigned 32)
  -> Slave.AxiSlaveIn dom                             -- ^ weights DRAM
  -> Vec NumKeyValueHeads (Slave.AxiSlaveIn dom)      -- ^ KV cache DRAM (one bank per KV head)
  -> Signal dom (Index NumLayers)
  -> Signal dom (Index SequenceLength)
  -> Signal dom (Maybe (ActivationBramAddr, FixedPoint)) -- ^ slot 0 init write (embedding)
  -> Signal dom Bool                                  -- ^ validIn
  -> Signal dom ActivationBramAddr                    -- ^ extBramRdAddr (drives BRAM when idle)
  -> LayerOutputs dom
activeLayerProcessor cycleCounter dramSlaveIn kvDramSlaves activeLayerIdx seqPos initWrPort inputValid extBramRdAddr =
  LayerOutputs
    { axiMasterOut    = singleAxiMaster
    , kvAxiMasterOuts = singleKvMasters
    , layerDone       = done
    , readyOut        = ready
    , bramRdDataOut   = bramRdData
    , ffnOut0         = ffnOut0Sig
    }
  where
    (singleAxiMaster, singleKvMasters, done, ready, bramRdData, ffnOut0Sig) =
      TransformerLayer.transformerLayer
        cycleCounter dramSlaveIn kvDramSlaves activeLayerIdx seqPos initWrPort inputValid extBramRdAddr

-- | 'activeLayerProcessor' with its outputs as a tuple, so each gets a named port.
activeLayerProcessorFlat :: forall dom.
  ( HiddenClockResetEnable dom
  , KnownNat (WordsPerFPVec HeadDimension)
  )
  => Signal dom (Unsigned 32)
  -> Slave.AxiSlaveIn dom
  -> Vec NumKeyValueHeads (Slave.AxiSlaveIn dom)
  -> Signal dom (Index NumLayers)
  -> Signal dom (Index SequenceLength)
  -> Signal dom (Maybe (ActivationBramAddr, FixedPoint))
  -> Signal dom Bool
  -> Signal dom ActivationBramAddr
  -> ( Master.AxiMasterOut dom
     , Vec NumKeyValueHeads (Master.AxiMasterOut dom)
     , Signal dom Bool        -- layerDone
     , Signal dom Bool        -- readyOut
     , Signal dom FixedPoint  -- bramRdDataOut
     , Signal dom FixedPoint  -- ffnOut0
     )
activeLayerProcessorFlat cycleCounter dramSlaveIn kvDramSlaves layerIdx seqPos initWrPort inputValid extBramRdAddr =
  ( axiMasterOut outputs, kvAxiMasterOuts outputs
  , layerDone outputs, readyOut outputs
  , bramRdDataOut outputs, ffnOut0 outputs )
  where
    outputs = activeLayerProcessor
      cycleCounter dramSlaveIn kvDramSlaves layerIdx seqPos initWrPort inputValid extBramRdAddr

-- | Standalone synthesis entry point, used by synth.sh in hierarchical mode.
{-# ANN layerRunnerTop
  (Synthesize
    { t_name   = "layer_runner"
    , t_inputs =
        [ PortName "clk"
        , PortName "rst"
        , PortName "en"
        , PortName "cycle_counter"
        , PortProduct "weights_dram" []
        , PortProduct "kv_dram"      []
        , PortName "layer_idx"
        , PortName "seq_pos"
        , PortName "init_wr"
        , PortName "input_valid"
        , PortName "ext_bram_rd_addr"
        ]
    , t_output = PortProduct ""
        [ PortProduct "weights_axi" []
        , PortProduct "kv_axi"      []
        , PortName "layer_done"
        , PortName "ready"
        , PortName "bram_rd_data"
        , PortName "ffn_out0"
        ]
    }) #-}
layerRunnerTop
  :: Clock System
  -> Reset System
  -> Enable System
  -> Signal System (Unsigned 32)
  -> Slave.AxiSlaveIn System
  -> Vec NumKeyValueHeads (Slave.AxiSlaveIn System)
  -> Signal System (Index NumLayers)
  -> Signal System (Index SequenceLength)
  -> Signal System (Maybe (ActivationBramAddr, FixedPoint))
  -> Signal System Bool
  -> Signal System ActivationBramAddr
  -> ( Master.AxiMasterOut System
     , Vec NumKeyValueHeads (Master.AxiMasterOut System)
     , Signal System Bool
     , Signal System Bool
     , Signal System FixedPoint
     , Signal System FixedPoint
     )
layerRunnerTop = exposeClockResetEnable activeLayerProcessorFlat
