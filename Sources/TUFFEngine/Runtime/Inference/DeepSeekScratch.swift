import Metal
import TUFFFormat

/// The working buffers of one DeepSeek V4.1 forward pass of up to `rows` rows.
/// Nothing in them outlives the pass. Large per-row intermediates (attention
/// queries/outputs, expert activations, batched FP16 inputs) are tiled over
/// `tileRows` so a 2,048-row prompt uses ~0.5 GB instead of ~1.6 GB.
final class DeepSeekScratch {
    /// Sub-batch width for large intermediates. A multiple of 64 (the largest
    /// batched-matmul tile) and 8 (the block kernels), so tiled execution is
    /// bit-identical to running all rows at once while keeping scratch lean.
    static let maxTileRows = 128
    /// Drafted tokens one pass can check, the pending one included.
    static let checkedRows = 8

    /// Rows held by tiled intermediate buffers.
    let tileRows: Int
    /// Scores one dispatch may write, in floats.
    let scoreCapacity: Int

    // FP32, `rows` rows each (`output` aliases `input`, which is dead before `output` is written).
    let stream, mixes, attentionMix, mlpMix, input, normed, output: MTLBuffer
    let keyValue, pooledRow, pooledScore: MTLBuffer
    let indexWeight, routerScores, guessScores: MTLBuffer
    // FP32, `tileRows` rows each.
    let rounded, queryLow, query, attended, outputLow, indexQuery, scoreTotals: MTLBuffer
    let gathered, gate, up, activation, down: MTLBuffer
    /// FP16, `rows` rows of the Engram layer that comes next.
    let engramRows: MTLBuffer
    /// A long block's keys and the projections it pools, with the window
    /// before it: rings that all layers share, one after the other.
    let blockRing: Int
    let blockWindow, blockValues, blockScores: MTLBuffer
    let windowTable, pooledTable, groupTable: MTLBuffer
    let scores, selected, slots, pairRow, pairWeight: MTLBuffer
    /// FP16 inputs of the batched products, and the grouped product's output.
    let halfInput, groupedOutput: MTLBuffer

    /// `ownRings` is for a block too long for the rings of the sequence.
    init(device: MTLDevice, config: ArchConfig, rows: Int, maxContext: Int, batched: Bool, ownRings: Bool = false,
         maxTileRows: Int = DeepSeekScratch.maxTileRows) throws {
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
        let tile = min(rows, max(1, maxTileRows))
        tileRows = tile
        let perRowScores = max(heads * (config.slidingWindow + pooled), maxContext)
        scoreCapacity = max(perRowScores, min(rows * perRowScores, 2 << 20))
        stream = try buffer(rows * deepseek.streams * hidden, "stream")
        mixes = try buffer(rows * (coefficients + 1), "mixes")
        attentionMix = try buffer(rows * coefficients, "attentionMix")
        mlpMix = try buffer(rows * coefficients, "mlpMix")
        input = try buffer(rows * hidden, "input")
        normed = try buffer(rows * hidden, "normed")
        rounded = try buffer(tile * hidden, "rounded")
        output = input
        queryLow = try buffer(tile * deepseek.queryRank, "queryLow")
        // Also holds an Engram layer's keys and value, before the query is needed.
        query = try buffer(tile * max(heads * headDim, (deepseek.streams + 1) * hidden), "query")
        // Also holds one tile of FP32 Engram rows while Engram projects them.
        attended = try buffer(tile * max(heads * headDim, engramWidth), "attended")
        keyValue = try buffer(rows * headDim, "keyValue")
        outputLow = try buffer(tile * lowWidth, "outputLow")
        pooledRow = try buffer(rows * headDim, "pooledRow")
        pooledScore = try buffer(rows * headDim, "pooledScore")
        indexQuery = try buffer(tile * deepseek.indexHeads * deepseek.indexHeadDim, "indexQuery")
        indexWeight = try buffer(max(rows * deepseek.indexHeadDim, tile * max(deepseek.indexHeads, deepseek.indexHeadDim)), "indexWeight")
        scoreTotals = try buffer(tile * heads, "scoreTotals")
        routerScores = try buffer(rows * config.numExperts, "routerScores")
        guessScores = try buffer(rows * config.numExperts, "guessScores")
        gathered = try buffer(tile * hidden, "gathered")
        gate = try buffer(tile * intermediate, "gate")
        up = try buffer(tile * intermediate, "up")
        activation = try buffer(tile * intermediate, "activation")
        // Decode keeps each expert's output apart until all of them are there.
        down = try buffer(max(tile, min(rows, Self.checkedRows) * config.topKExperts) * hidden, "down")
        engramRows = try buffer(rows * engramWidth, "engram", stride: 2)
        blockRing = ownRings ? config.slidingWindow + rows : 0
        blockWindow = try buffer(blockRing * headDim, "blockWindow", stride: 2)
        blockValues = try buffer(blockRing * headDim, "blockValues")
        blockScores = try buffer(blockRing * headDim, "blockScores")
        windowTable = try buffer(rows * deepseek.ropeHeadDim, "windowTable")
        pooledTable = try buffer(rows * deepseek.ropeHeadDim, "pooledTable")
        groupTable = try buffer(rows * deepseek.ropeHeadDim, "groupTable")
        scores = try buffer(scoreCapacity, "scores")
        selected = try buffer(rows * pooled, "selected")
        slots = try buffer(rows * (config.slidingWindow + pooled), "slots")
        pairRow = try buffer(rows * config.topKExperts, "pairRow")
        pairWeight = try buffer(rows * config.topKExperts, "pairWeight")
        let halfCount = batched ? tile * max(heads * headDim, engramWidth, hidden) : 0
        halfInput = try buffer(halfCount, "halfInput", stride: 2)
        groupedOutput = try buffer((batched ? tile : 0) * lowWidth, "groupedOutput")
    }
}
