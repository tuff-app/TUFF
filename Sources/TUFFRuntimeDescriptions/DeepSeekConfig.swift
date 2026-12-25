import Foundation

/// DeepSeek V4.1's own geometry: compressed sparse attention, manifold
/// hyper-connections, the two Engram tables and the DSpark drafter. Zeroed for
/// every other architecture.
///
/// Attention has one key/value vector per token, shared by all heads. Layers
/// with a compression ratio of 0 see only the last `slidingWindow` tokens. The
/// others also see the tokens before that, pooled `ratio` at a time: a layer in
/// `kvSourceLayers` writes the pooled rows and the layers after it read them,
/// and a layer in `indexSourceLayers` picks the `indexTopK` rows its successors
/// attend to.
public struct DeepSeekConfig: Sendable, Equatable {
    /// One per layer: 0, 1 or 2.
    public let compressRatios: [Int]
    public let kvSourceLayers: [Int]
    public let indexSourceLayers: [Int]
    public let ropeHeadDim: Int
    public let queryRank: Int
    public let outputRank: Int
    public let outputGroups: Int
    public let compressRopeTheta: Double
    public let indexHeads: Int
    public let indexHeadDim: Int
    public let indexTopK: Int
    /// The index layer that also chooses the blocks later index layers search.
    public let candidateSourceLayer: Int
    public let candidateTopBlocks: Int
    public let candidateBlockSize: Int
    public let streams: Int
    public let sinkhornIterations: Int
    public let hyperEpsilon: Double
    public let normEpsilon: Double
    public let routedScale: Double
    public let engramLayers: [Int]
    public let engramRows: [Int]
    public let engramMaxNgram: Int
    public let engramVocabBase: Int
    public let engramHeads: Int
    public let engramHeadDim: Int
    public let engramPadToken: Int
    public let engramCompressedVocab: Int
    /// Odd hash multipliers, one per n-gram position in each Engram layer.
    /// The publisher draws them from a seeded NumPy generator.
    public let engramMultipliers: [[Int64]]
    public let draftLayers: Int
    public let draftBlock: Int
    public let draftNoiseToken: Int
    public let draftTargetLayers: [Int]
    public let draftMarkovRank: Int
    public let draftExperts: Int
    public let draftTopK: Int

    public init(compressRatios: [Int], kvSourceLayers: [Int], indexSourceLayers: [Int],
                ropeHeadDim: Int, queryRank: Int, outputRank: Int, outputGroups: Int,
                compressRopeTheta: Double, indexHeads: Int, indexHeadDim: Int, indexTopK: Int,
                candidateSourceLayer: Int, candidateTopBlocks: Int, candidateBlockSize: Int,
                streams: Int, sinkhornIterations: Int, hyperEpsilon: Double, normEpsilon: Double,
                routedScale: Double, engramLayers: [Int], engramRows: [Int], engramMaxNgram: Int,
                engramVocabBase: Int, engramHeads: Int, engramHeadDim: Int, engramPadToken: Int,
                engramCompressedVocab: Int, engramMultipliers: [[Int64]], draftLayers: Int, draftBlock: Int, draftNoiseToken: Int,
                draftTargetLayers: [Int], draftMarkovRank: Int, draftExperts: Int, draftTopK: Int) {
        self.compressRatios = compressRatios
        self.kvSourceLayers = kvSourceLayers
        self.indexSourceLayers = indexSourceLayers
        self.ropeHeadDim = ropeHeadDim
        self.queryRank = queryRank
        self.outputRank = outputRank
        self.outputGroups = outputGroups
        self.compressRopeTheta = compressRopeTheta
        self.indexHeads = indexHeads
        self.indexHeadDim = indexHeadDim
        self.indexTopK = indexTopK
        self.candidateSourceLayer = candidateSourceLayer
        self.candidateTopBlocks = candidateTopBlocks
        self.candidateBlockSize = candidateBlockSize
        self.streams = streams
        self.sinkhornIterations = sinkhornIterations
        self.hyperEpsilon = hyperEpsilon
        self.normEpsilon = normEpsilon
        self.routedScale = routedScale
        self.engramLayers = engramLayers
        self.engramRows = engramRows
        self.engramMaxNgram = engramMaxNgram
        self.engramVocabBase = engramVocabBase
        self.engramHeads = engramHeads
        self.engramHeadDim = engramHeadDim
        self.engramPadToken = engramPadToken
        self.engramCompressedVocab = engramCompressedVocab
        self.engramMultipliers = engramMultipliers
        self.draftLayers = draftLayers
        self.draftBlock = draftBlock
        self.draftNoiseToken = draftNoiseToken
        self.draftTargetLayers = draftTargetLayers
        self.draftMarkovRank = draftMarkovRank
        self.draftExperts = draftExperts
        self.draftTopK = draftTopK
    }

    public static let none = DeepSeekConfig(
        compressRatios: [], kvSourceLayers: [], indexSourceLayers: [], ropeHeadDim: 0,
        queryRank: 0, outputRank: 0, outputGroups: 0, compressRopeTheta: 0, indexHeads: 0,
        indexHeadDim: 0, indexTopK: 0, candidateSourceLayer: 0, candidateTopBlocks: 0,
        candidateBlockSize: 0, streams: 0, sinkhornIterations: 0, hyperEpsilon: 0,
        normEpsilon: 0, routedScale: 0, engramLayers: [], engramRows: [], engramMaxNgram: 0,
        engramVocabBase: 0, engramHeads: 0, engramHeadDim: 0, engramPadToken: 0,
        engramCompressedVocab: 0, engramMultipliers: [], draftLayers: 0, draftBlock: 0, draftNoiseToken: 0,
        draftTargetLayers: [], draftMarkovRank: 0, draftExperts: 0, draftTopK: 0)

    public var isEnabled: Bool { streams > 0 }

    /// Table rows one token reads in one Engram layer: every head of every
    /// n-gram length from 2 up.
    public var engramRowsPerToken: Int { max(0, engramMaxNgram - 1) * engramHeads }

    /// Prompt rows one forward pass reads. Any block touches nearly every
    /// expert of every layer, about 289 GB for the released checkpoint, so a
    /// larger block spreads one read of the model over more tokens. Tiled
    /// intermediate buffers keep 4,096 rows under 0.75 GB of scratch, and
    /// 8,192, for Macs with 24 GB or more, under 1.5 GB.
    public static func maximumBlockRows(physicalMemory: UInt64) -> Int {
        physicalMemory >= 24 << 30 ? 8_192 : 4_096
    }

    /// Effective DeepSeek prefill block size for a requested chunk size.
    /// Asking for the shared ceiling (`2,048`) expands to `maximumBlockRows`
    /// so longer prompts read the experts once instead of twice.
    public static func effectiveBlockRows(for requestedChunkTokens: Int,
                                          physicalMemory: UInt64 = ProcessInfo.processInfo.physicalMemory) -> Int {
        let maximumBlockRows = maximumBlockRows(physicalMemory: physicalMemory)
        if requestedChunkTokens >= PrefillRuntimeConfig.maxChunkTokens {
            return maximumBlockRows
        }
        return min(maximumBlockRows, max(1, requestedChunkTokens))
    }

    /// Rows of the longest block that goes straight into a sequence's rings. A
    /// longer one has rings of its own while it runs, and leaves its last rows
    /// in a second set.
    public static let shortBlockRows = 128

    /// Scratch a prompt row takes, about 142 KB, rounded up.
    public static let scratchBytesPerRow = 160_000

    /// Slots a layer needs before a prompt block can use its own cache.
    private static let slotsPerLayer = 16

    /// Whether all layers share one small set of expert buffers instead of
    /// each keeping its own cache. One rule for the runner and for Auto, which
    /// has to charge the memory the runner will use. The released checkpoint's
    /// caches take 12 GB, so Macs below 48 GB share.
    public static func sharesExpertBuffers(expertStride: UInt64, layers: Int, physicalMemory: UInt64) -> Bool {
        let perLayer = expertStride.multipliedReportingOverflow(by: UInt64(slotsPerLayer))
        let all = perLayer.partialValue.multipliedReportingOverflow(by: UInt64(max(0, layers)))
        return perLayer.overflow || all.overflow || all.partialValue > physicalMemory / 4
    }

    /// Fewest buffers the shared set holds: one row's experts for the layer
    /// running and for the next one being read.
    public static func minimumSharedExperts(topK: Int) -> Int { 2 * topK }
}
