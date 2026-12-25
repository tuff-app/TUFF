import Metal
import TUFFFormat

/// The working buffers of one DeepSeek V4.1 forward pass of up to `rows` rows.
/// Nothing in them outlives the pass.
final class DeepSeekScratch {
    /// Scores one dispatch may write, in floats.
    let scoreCapacity: Int

    // FP32, `rows` rows each.
    let stream, mixes, attentionMix, mlpMix, input, normed, rounded, output: MTLBuffer
    let queryLow, query, attended, keyValue, outputLow, pooledRow, pooledScore: MTLBuffer
    let indexQuery, indexWeight, scoreTotals, routerScores, guessScores: MTLBuffer
    let gathered, gate, up, activation, down: MTLBuffer
    let engramRows: [MTLBuffer]
    let windowTable, pooledTable, groupTable: MTLBuffer
    let scores, selected, slots, pairRow, pairWeight: MTLBuffer
    /// FP16 inputs of the batched products, and the grouped product's output.
    let halfInput, groupedOutput: MTLBuffer

    init(device: MTLDevice, config: ArchConfig, rows: Int, maxContext: Int, batched: Bool) throws {
        func buffer(_ count: Int, _ label: String, stride: Int = 4) throws -> MTLBuffer {
            guard let buffer = device.makeBuffer(length: max(4, count) * stride, options: .storageModeShared) else {
                throw ModelError.residentBufferWrapFailed
            }
            buffer.label = "deepseek." + label
            return buffer
        }
        let deepseek = config.deepseek
        let hidden = config.hiddenSize, headDim = config.headDim, heads = config.numHeads
        let intermediate = config.moeIntermediateSize
        let engramWidth = deepseek.engramRowsPerToken * deepseek.engramHeadDim
        let lowWidth = deepseek.outputGroups * deepseek.outputRank
        let coefficients = deepseek.streams * (deepseek.streams + 2)
        let pooled = deepseek.kvSourceLayers.isEmpty ? 0 : deepseek.indexTopK
        scoreCapacity = max(heads * (config.slidingWindow + pooled), maxContext, rows > 1 ? 8 << 20 : 0)
        stream = try buffer(rows * deepseek.streams * hidden, "stream")
        mixes = try buffer(rows * (coefficients + 1), "mixes")
        attentionMix = try buffer(rows * coefficients, "attentionMix")
        mlpMix = try buffer(rows * coefficients, "mlpMix")
        input = try buffer(rows * hidden, "input")
        normed = try buffer(rows * hidden, "normed")
        rounded = try buffer(rows * hidden, "rounded")
        output = try buffer(rows * hidden, "output")
        queryLow = try buffer(rows * deepseek.queryRank, "queryLow")
        // Also holds an Engram layer's keys and value, before the query is needed.
        query = try buffer(rows * max(heads * headDim, (deepseek.streams + 1) * hidden), "query")
        attended = try buffer(rows * heads * headDim, "attended")
        keyValue = try buffer(rows * headDim, "keyValue")
        outputLow = try buffer(rows * lowWidth, "outputLow")
        pooledRow = try buffer(rows * headDim, "pooledRow")
        pooledScore = try buffer(rows * headDim, "pooledScore")
        indexQuery = try buffer(rows * deepseek.indexHeads * deepseek.indexHeadDim, "indexQuery")
        indexWeight = try buffer(rows * max(deepseek.indexHeads, deepseek.indexHeadDim), "indexWeight")
        scoreTotals = try buffer(rows * heads, "scoreTotals")
        routerScores = try buffer(rows * config.numExperts, "routerScores")
        guessScores = try buffer(config.numExperts, "guessScores")
        gathered = try buffer(rows * hidden, "gathered")
        gate = try buffer(rows * intermediate, "gate")
        up = try buffer(rows * intermediate, "up")
        activation = try buffer(rows * intermediate, "activation")
        // One row keeps each expert's output apart until all of them are there.
        down = try buffer(max(rows, config.topKExperts) * hidden, "down")
        engramRows = try deepseek.engramLayers.map { try buffer(rows * engramWidth, "engram.\($0)") }
        windowTable = try buffer(rows * deepseek.ropeHeadDim, "windowTable")
        pooledTable = try buffer(rows * deepseek.ropeHeadDim, "pooledTable")
        groupTable = try buffer(rows * deepseek.ropeHeadDim, "groupTable")
        scores = try buffer(scoreCapacity, "scores")
        selected = try buffer(rows * pooled, "selected")
        slots = try buffer(rows * (config.slidingWindow + pooled), "slots")
        pairRow = try buffer(rows * config.topKExperts, "pairRow")
        pairWeight = try buffer(rows * config.topKExperts, "pairWeight")
        let batchedRows = batched ? rows : 0
        halfInput = try buffer(batchedRows * max(heads * headDim, engramWidth, hidden), "halfInput", stride: 2)
        groupedOutput = try buffer(batchedRows * lowWidth, "groupedOutput")
    }
}
