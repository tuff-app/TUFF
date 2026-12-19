import Foundation
import Testing
import TUFFModelMetadata
import TUFFRuntimeDescriptions

@testable import TUFFRepackCore

extension RemotePayloadCopyTests {
  /// A whole install of a 3-bit model whose routed experts mix 2, 3 and 5
  /// bits. The runtime's own manifest and schema checks have to accept it, and
  /// every code in every installed weight has to be the number the source had.
  @Test func lowBitQwenInstallLoadsAndKeepsEveryCode() async throws {
    let snapshotDir = tmpDirForRemote("lowbit-snap")
    let remoteOutput = tmpPathForRemote("lowbit-remote")
    defer { cleanUpRemote([snapshotDir, remoteOutput]) }
    let snapshot = try SyntheticSnapshot.buildQwen(
      at: snapshotDir,
      seed: 0x0303_0205_0303_0205,
      bits: 3,
      routerBits: 3,
      expertBits: [2, 5, 3])

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: true)
    // A 4 KB write tile, so most weights are widened across several tiles.
    let result = try await RemoteStreamingRepacker(
      options: RemoteStreamingRepackOptions(
        repoID: "owner/model",
        revision: "main",
        outputDir: remoteOutput,
        rangeChunkBytes: 4096,
        writeTileBytes: 4096,
        minFreeReserveBytes: 0,
        overwrite: true,
        downloadSession: fakeHFSession(),
        baseURL: URL(string: "https://hf.test")!,
        retryBaseDelayNs: 0,
        verifiedFileMemo: VerifiedFileMemo(directory: nil))
    ).run()

    let manifestData = try Data(contentsOf: URL(fileURLWithPath:
      (remoteOutput as NSString).appendingPathComponent("manifest.json")))
    let manifest = try JSONSerialization.jsonObject(with: manifestData) as! [String: Any]
    let quant = manifest["quant"] as! [String: [String: Any]]
    #expect(quant["embedding"]?["weightBits"] as? Int == 4)
    #expect(quant["attention"]?["weightBits"] as? Int == 4)
    #expect(quant["router"]?["weightBits"] as? Int == 8)
    #expect(quant["sharedExpert"]?["weightBits"] as? Int == 4)
    #expect(quant["routedExpert"]?["weightBits"] as? Int == 5)

    // What the app runs before it loads a model.
    let config = ArchConfig(
      hiddenSize: 128, intermediateSize: 64, moeIntermediateSize: 64,
      numHeads: 2, numKVHeads: 2, numFullKVHeads: 2,
      headDim: 64, fullHeadDim: 64, vocabSize: 256,
      slidingWindow: 0, finalLogitSoftcap: 0,
      ropeTheta: 10_000_000, fullRopeTheta: 10_000_000,
      partialRotaryFactor: 0.25, numLayers: 4, numExperts: 2, topKExperts: 2,
      tieWordEmbeddings: false, attentionKEqV: false,
      fullAttentionLayerMask: [2, 2, 2, 1], hiddenActivation: "silu",
      family: .qwen36, variant: .qwen36_35B_A3B,
      feedForwardKind: .mixtureOfExperts,
      attnOutputGate: true, attentionScale: 1.0 / 8.0,
      embeddingScaledBySqrtHidden: false, routerScaled: false,
      ffnSandwichNorms: false, sharedExpertGated: true, ropeNeoxSubdim: true,
      linearAttention: LinearAttentionConfig(
        numKHeads: 2, numVHeads: 4, keyHeadDim: 32, valueHeadDim: 32,
        convKernelSize: 4))
    let directory = URL(fileURLWithPath: remoteOutput)
    let loaded = try ManifestReader.load(directoryURL: directory, expecting: config)
    #expect(loaded.quant?.routedExpert.weightBits == 5)
    try ModelRuntimeSchemaValidator.validate(directory: directory, expecting: config)

    let verify = try VerifiedInstallTool.run(
      options: VerifyInstallOptions(inputGTurbo: remoteOutput))
    #expect(verify.unexpectedEntries.isEmpty)

    // Every planned copy, read back from the installed files.
    let shard = try Data(contentsOf: URL(fileURLWithPath: snapshot.shardPath))
    let copies = try RangeCopyPlanner.plan(
      repackPlan: result.plan, rangeChunkBytes: 4096).scalarCopies
    var installed: [String: Data] = [:]
    var widened: [String: Int] = [:]
    for copy in copies {
      let relative = copy.destinationPath.contains("/packed_experts/")
        ? "packed_experts/" + (copy.destinationPath as NSString).lastPathComponent
        : (copy.destinationPath as NSString).lastPathComponent
      if installed[relative] == nil {
        installed[relative] = try Data(contentsOf: URL(fileURLWithPath:
          (remoteOutput as NSString).appendingPathComponent(relative)))
      }
      let source = [UInt8](shard.subdata(
        in: Int(copy.sourceOffset)..<Int(copy.sourceOffset + copy.size)))
      let written = [UInt8](installed[relative]!.subdata(
        in: Int(copy.destinationOffset)..<Int(copy.destinationOffset + copy.destinationSize)))
      switch copy.transform {
      case .identity:
        #expect(written == source, "\(relative) at \(copy.destinationOffset)")
      case .widenCodes(let from, let to):
        #expect(lowBitCodes(in: written, bits: to) == lowBitCodes(in: source, bits: from),
                "\(relative) at \(copy.destinationOffset), \(from) to \(to)")
        widened[relative == "model_weights.bin" ? "resident \(from) to \(to)"
                  : "routed \(from) to \(to)", default: 0] += 1
      default:
        continue
      }
    }
    // Resident weights to 4, routers to 8, and the 2- and 3-bit experts to 5.
    #expect(Set(widened.keys) == [
      "resident 3 to 4", "resident 3 to 8", "routed 2 to 5", "routed 3 to 5",
    ])
  }
}

/// Packed codes read one bit at a time.
private func lowBitCodes(in bytes: [UInt8], bits: Int) -> [UInt8] {
  (0..<(bytes.count * 8 / bits)).map { index in
    var value: UInt8 = 0
    for bit in 0..<bits {
      let position = index * bits + bit
      value |= ((bytes[position / 8] >> UInt8(position % 8)) & 1) << UInt8(bit)
    }
    return value
  }
}
