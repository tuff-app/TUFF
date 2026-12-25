import Foundation
import TUFFRuntimeDescriptions

/// The pinned DeepSeek V4.1 Flash architecture. The runtime is written for
/// exactly this shape, so a checkpoint whose configuration differs in any
/// field the runtime depends on is refused instead of being repacked into
/// something that loads and produces wrong text.
extension ArchInfo {
    static func loadValidatedDeepSeek(configPath: String) throws -> ArchInfo {
        let data = try Data(contentsOf: URL(fileURLWithPath: configPath))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let text = root["text_config"] as? [String: Any],
              let rope = text["rope_scaling"] as? [String: Any],
              let layout = root["omlx_deepseek_v41"] as? [String: Any],
              let modules = layout["quantized_modules"] as? [String: [String: Any]],
              let tables = layout["engram_tables"] as? [String: [String: Any]] else {
            throw RepackError.configJsonInvalid(path: configPath,
                detail: "DeepSeek configuration has no text, rope or quantization section")
        }
        let arch = ArchConfig.deepseekV41Flash
        let ds = arch.deepseek
        let exact: [(String, Int)] = [
            ("vocab_size", arch.vocabSize), ("hidden_size", arch.hiddenSize),
            ("moe_intermediate_size", arch.moeIntermediateSize), ("num_hidden_layers", arch.numLayers),
            ("num_attention_heads", arch.numHeads), ("num_key_value_heads", 1), ("head_dim", arch.headDim),
            ("qk_rope_head_dim", ds.ropeHeadDim), ("q_lora_rank", ds.queryRank),
            ("o_lora_rank", ds.outputRank), ("o_groups", ds.outputGroups),
            ("n_routed_experts", arch.numExperts), ("n_shared_experts", 1),
            ("num_experts_per_tok", arch.topKExperts), ("sliding_window", arch.slidingWindow),
            ("index_n_heads", ds.indexHeads), ("index_head_dim", ds.indexHeadDim), ("index_topk", ds.indexTopK),
            ("candidate_source_layer_id", ds.candidateSourceLayer),
            ("candidate_topk_blocks", ds.candidateTopBlocks), ("candidate_block_size", ds.candidateBlockSize),
            ("hc_mult", ds.streams), ("hc_sinkhorn_iters", ds.sinkhornIterations),
            ("engram_max_ngram_size", ds.engramMaxNgram), ("engram_vocab_size", ds.engramVocabBase),
            ("engram_n_heads", ds.engramHeads), ("engram_head_dim", ds.engramHeadDim),
            ("engram_pad_token_id", ds.engramPadToken),
            ("engram_compressed_vocab_size", ds.engramCompressedVocab),
            ("num_nextn_predict_layers", ds.draftLayers), ("dspark_block_size", ds.draftBlock),
            ("dspark_noise_token_id", ds.draftNoiseToken), ("dspark_markov_rank", ds.draftMarkovRank),
            ("dspark_n_routed_experts", ds.draftExperts), ("dspark_num_experts_per_tok", ds.draftTopK)]
        let numbers: [(String, Double)] = [
            ("swiglu_limit", arch.swigluLimit), ("rms_norm_eps", ds.normEpsilon), ("rope_theta", arch.ropeTheta),
            ("compress_rope_theta", ds.compressRopeTheta), ("routed_scaling_factor", ds.routedScale),
            ("hc_eps", ds.hyperEpsilon)]
        let yarn: [(String, Double)] = [("factor", 16), ("beta_fast", 32), ("beta_slow", 1),
                                        ("original_max_position_embeddings", 65_536)]
        let lists: [(String, [Int])] = [
            // The last entries are the drafter's layers, which see their window only.
            ("compress_ratios", ds.compressRatios + Array(repeating: 0, count: ds.draftLayers)),
            ("kv_source_layer_ids", ds.kvSourceLayers), ("index_source_layer_ids", ds.indexSourceLayers),
            ("engram_layer_ids", ds.engramLayers), ("engram_num_embeddings", ds.engramRows),
            ("dspark_target_layer_ids", ds.draftTargetLayers)]
        func close(_ value: Any?, _ expected: Double) -> Bool {
            guard let number = (value as? NSNumber)?.doubleValue else { return false }
            return abs(number - expected) <= 1e-9 * abs(expected)
        }
        guard root["model_type"] as? String == "deepseek_v41",
              exact.allSatisfy({ (text[$0.0] as? NSNumber)?.intValue == $0.1 }),
              numbers.allSatisfy({ close(text[$0.0], $0.1) }),
              rope["rope_type"] as? String == "yarn", yarn.allSatisfy({ close(rope[$0.0], $0.1) }),
              lists.allSatisfy({ text[$0.0] as? [Int] == $0.1 }),
              text["hidden_act"] as? String == "silu", text["scoring_func"] as? String == "sqrtsoftplus",
              text["norm_topk_prob"] as? Bool == true, text["attention_bias"] as? Bool == false,
              text["tie_word_embeddings"] as? Bool == false else {
            throw RepackError.configJsonInvalid(path: configPath,
                detail: "DeepSeek configuration differs from the pinned DeepSeek V4.1 Flash architecture")
        }
        guard (layout["version"] as? NSNumber)?.intValue == 1,
              modules.allSatisfy({ name, value in
                  let expert = name.contains(".ffn.experts.")
                  return value["mode"] as? String == (expert ? "mxfp4" : "mxfp8")
                      && (value["bits"] as? NSNumber)?.intValue == (expert ? 4 : 8)
              }),
              Set(tables.keys) == Set(ds.engramLayers.map { "language_model.layers.\($0).engram.embed" }),
              tables.values.allSatisfy({
                  $0["mode"] as? String == "affine" && ($0["bits"] as? NSNumber)?.intValue == 4
                      && ($0["group_size"] as? NSNumber)?.intValue == 32
              }) else {
            throw RepackError.configJsonInvalid(path: configPath,
                detail: "DeepSeek weights are not in the MXFP4, MXFP8 and 4-bit Engram formats this build reads")
        }
        return deepSeek(arch)
    }

    static func deepSeek(_ arch: ArchConfig) -> ArchInfo {
        ArchInfo(hiddenSize: arch.hiddenSize, intermediateSize: arch.intermediateSize,
            moeIntermediateSize: arch.moeIntermediateSize, numHeads: arch.numHeads,
            numKVHeads: arch.numKVHeads, numFullKVHeads: arch.numFullKVHeads, headDim: arch.headDim,
            fullHeadDim: arch.fullHeadDim, vocabSize: arch.vocabSize, slidingWindow: arch.slidingWindow,
            finalLogitSoftcap: arch.finalLogitSoftcap, ropeTheta: arch.ropeTheta,
            fullRopeTheta: arch.fullRopeTheta, partialRotaryFactor: arch.partialRotaryFactor,
            numLayers: arch.numLayers, numExperts: arch.numExperts, topKExperts: arch.topKExperts,
            tieWordEmbeddings: arch.tieWordEmbeddings, attentionKEqV: arch.attentionKEqV,
            fullAttentionLayerMask: arch.fullAttentionLayerMask, hiddenActivation: arch.hiddenActivation,
            family: .deepseekV41, variant: .deepseekV41Flash, feedForwardKind: .mixtureOfExperts,
            attnOutputGate: arch.attnOutputGate, attentionScale: arch.attentionScale,
            embeddingScaledBySqrtHidden: false, routerScaled: false, ffnSandwichNorms: false,
            sharedExpertGated: false, ropeNeoxSubdim: arch.ropeNeoxSubdim)
    }
}
