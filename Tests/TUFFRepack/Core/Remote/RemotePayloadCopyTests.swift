import Foundation
import TUFFModelMetadata
import Synchronization
import Testing
@testable import TUFFRepackCore

final class FakeHFURLProtocol: URLProtocol, @unchecked Sendable {
    private static let accessLock = NSRecursiveLock()
    nonisolated(unsafe) static var files: [String: Data] = [:]
    nonisolated(unsafe) static var commit = "cc499c86a958ea7f05cffaa91c7e7243240dabbe"
    nonisolated(unsafe) static var failures: [String: [FakeFailure]] = [:]
    nonisolated(unsafe) static var requestCounts: [String: Int] = [:]
    nonisolated(unsafe) static var requestedRanges: [String: [String]] = [:]
    nonisolated(unsafe) static var etagOverrides: [String: String] = [:]
    nonisolated(unsafe) static var xetHashOverrides: [String: String] = [:]

    override class func canInit(with request: URLRequest) -> Bool {
        request.url?.host == "hf.test"
    }

    override class func canonicalRequest(for request: URLRequest) -> URLRequest {
        request
    }

    override func startLoading() {
        Self.accessLock.lock()
        defer { Self.accessLock.unlock() }
        guard let url = request.url,
              let filename = Self.filename(from: url) else {
            let response = HTTPURLResponse(url: request.url!,
                                           statusCode: 404,
                                           httpVersion: nil,
                                           headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        let method = request.httpMethod ?? "GET"
        let key = "\(method):\(filename)"
        Self.requestCounts[key, default: 0] += 1
        if let range = request.value(forHTTPHeaderField: "Range") {
            Self.requestedRanges[filename, default: []].append(range)
        }
        let failure = Self.nextFailure(for: key)
        switch failure {
        case .url(let code):
            client?.urlProtocol(self, didFailWithError: URLError(code))
            return
        case .http(let status):
            let response = HTTPURLResponse(url: url,
                                           statusCode: status,
                                           httpVersion: nil,
                                           headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        case .response(let status, let headers, let body):
            let response = HTTPURLResponse(
                url: url,
                statusCode: status,
                httpVersion: nil,
                headerFields: headers)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocol(self, didLoad: body)
            client?.urlProtocolDidFinishLoading(self)
            return
        case .truncatedBody, .pass, nil:
            break
        }

        guard let data = Self.files[filename] else {
            let response = HTTPURLResponse(url: request.url!,
                                           statusCode: 404,
                                           httpVersion: nil,
                                           headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        if method == "HEAD" {
            let headers = baseHeaders(filename: filename,
                                      data: data,
                                      contentLength: data.count)
            let response = HTTPURLResponse(url: url,
                                           statusCode: 200,
                                           httpVersion: nil,
                                           headerFields: headers)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }

        let range = request.value(forHTTPHeaderField: "Range")
        guard let (start, end) = parseRange(range, fileSize: data.count) else {
            let response = HTTPURLResponse(url: url,
                                           statusCode: 416,
                                           httpVersion: nil,
                                           headerFields: nil)!
            client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
            client?.urlProtocolDidFinishLoading(self)
            return
        }
        let expectedLength = end - start + 1
        let body: Data
        if failure == .truncatedBody {
            body = start < end ? Data(data[start..<end]) : Data()
        } else {
            body = Data(data[start...end])
        }
        var headers = baseHeaders(filename: filename,
                                  data: data,
                                  contentLength: expectedLength)
        headers["Content-Range"] = "bytes \(start)-\(end)/\(data.count)"
        let response = HTTPURLResponse(url: url,
                                       statusCode: 206,
                                       httpVersion: nil,
                                       headerFields: headers)!
        client?.urlProtocol(self, didReceive: response, cacheStoragePolicy: .notAllowed)
        client?.urlProtocol(self, didLoad: Data(body))
        client?.urlProtocolDidFinishLoading(self)
    }

    override func stopLoading() {}

    func baseHeaders(filename: String,
                             data: Data,
                             contentLength: Int) -> [String: String] {
        var headers = [
            "X-Repo-Commit": Self.commit,
            "X-Linked-Size": "\(data.count)",
            "X-Linked-ETag": Self.etagOverrides[filename] ?? "\"\(filename)-etag\"",
            "Accept-Ranges": "bytes",
            "Content-Length": "\(contentLength)",
            "Content-Encoding": "identity",
        ]
        if let xetHash = Self.xetHashOverrides[filename] {
            headers["X-Xet-Hash"] = xetHash
            headers["ETag"] = "\"\(xetHash)\""
        }
        return headers
    }

    static func filename(from url: URL) -> String? {
        let parts = url.path.split(separator: "/").map(String.init)
        guard let resolveIndex = parts.firstIndex(of: "resolve"),
              parts.count > resolveIndex + 2 else {
            return nil
        }
        return parts[(resolveIndex + 2)...].joined(separator: "/")
    }

    static func nextFailure(for key: String) -> FakeFailure? {
        guard var queue = failures[key], !queue.isEmpty else { return nil }
        let failure = queue.removeFirst()
        failures[key] = queue
        return failure
    }

    func parseRange(_ value: String?, fileSize: Int) -> (Int, Int)? {
        guard let value, value.hasPrefix("bytes=") else { return nil }
        let body = value.dropFirst("bytes=".count)
        let parts = body.split(separator: "-", maxSplits: 1)
        guard parts.count == 2,
              let start = Int(parts[0]),
              let end = Int(parts[1]),
              start >= 0,
              end >= start,
              end < fileSize else {
            return nil
        }
        return (start, end)
    }
}

enum FakeFailure: Equatable {
    case url(URLError.Code)
    case http(Int)
    case response(status: Int, headers: [String: String], body: Data)
    case truncatedBody
    /// Serve this request normally; queued ahead of a later failure.
    case pass
}

let remoteTokenizerJSON = Data(#"{"model":{"type":"BPE"}}"#.utf8)
let remoteTokenizerConfigJSON = Data(#"{"tokenizer_class":"PreTrainedTokenizerFast"}"#.utf8)
let remoteSpecialTokensMapJSON = Data(#"{"eos_token":"<eos>"}"#.utf8)
let remoteChatTemplateJinja = Data("{{ bos_token }}".utf8)

@Suite(.serialized)
struct RemotePayloadCopyTests {
  @Test func remotePayloadCopyCompletes() async throws {
    let snapshotDir = tmpDirForRemote("snap")
    let remoteOutput = tmpPathForRemote("remote")
    defer { cleanUpRemote([snapshotDir, remoteOutput]) }
    let snapshot = try SyntheticSnapshot.build(
      at: snapshotDir,
      seed: 0x1020_3040_5060_7080)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: true)
    let recorder = InstallProgressRecorder()

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(
        outputDir: remoteOutput,
        session: fakeHFSession())
    ).run { recorder.append($0) }

    #expect(result.reusedBytes == 0)
    #expect(result.downloadedThisRunBytes == result.remoteBytesToDownload)
    for relativePath in [
      "model_weights.bin",
      "packed_experts/layout.json",
      "packed_experts/layer_00.bin",
      "packed_experts/layer_01.bin",
      "manifest.json",
    ] {
      let remote = (remoteOutput as NSString).appendingPathComponent(relativePath)
      #expect(FileManager.default.fileExists(atPath: remote))
    }
    #expect(recorder.values.contains(.finalizing))
    try assertRemoteTokenizerFilesRecorded(
      outputDir: remoteOutput,
      expectsOptionalSpecialTokens: true)
  }

  @Test func cancellationPreservesCommittedRangesForResume() async throws {
    let snapshotDir = tmpDirForRemote("snap-resume")
    let output = tmpPathForRemote("remote-resume")
    defer { cleanUpRemote([snapshotDir, output]) }
    let snapshot = try SyntheticSnapshot.build(
      at: snapshotDir,
      seed: 0x56_4738_2910)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snapshot,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false)
    let seen = Mutex<[UInt64: Int]>([:])
    let task = Task {
      try await RemoteStreamingRepacker(
        options: remoteOptions(outputDir: output, session: fakeHFSession())
      ).run { progress in
        guard case .copyingPayload(_, let downloaded, _) = progress,
              downloaded > 0 else { return }
        let count = seen.withLock {
          $0[downloaded, default: 0] += 1
          return $0[downloaded] ?? 0
        }
        if count == 3 {
          withUnsafeCurrentTask { $0?.cancel() }
        }
      }
    }
    await #expect(throws: CancellationError.self) {
      _ = try await task.value
    }

    let checkpoint = try RemoteInstallCheckpoint.load(from: output + ".resume.json")
    #expect(!checkpoint.completedRanges.isEmpty)

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(
        outputDir: output,
        session: fakeHFSession(),
        resume: true)
    ).run()
    #expect(result.reusedBytes > 0)
    #expect(result.downloadedThisRunBytes < result.remoteBytesToDownload)
    #expect(FileManager.default.fileExists(
      atPath: (output as NSString).appendingPathComponent("manifest.json")))
  }

  @Test func remoteRangeRetriesURLErrorAndCompletes() async throws {
    let snapshotDir = tmpDirForRemote("snap-retry-url")
    let remoteOutput = tmpPathForRemote("remote-retry-url")
    defer { cleanUpRemote([snapshotDir, remoteOutput]) }
    let snap = try SyntheticSnapshot.build(at: snapshotDir, seed: 0x8877_6655_4433)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snap,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false)
    FakeHFURLProtocol.failures["GET:model-00001-of-00001.safetensors"] = [
      .url(.networkConnectionLost),
      .url(.timedOut),
    ]
    let audit = RepackAudit()
    let recorder = InstallProgressRecorder()

    let result = try await RemoteStreamingRepacker(
      options: remoteOptions(outputDir: remoteOutput, session: fakeHFSession()),
      audit: audit
    ).run { recorder.append($0) }

    #expect(audit.remoteRangeRetries == 2)
    #expect((FakeHFURLProtocol.requestCounts["GET:model-00001-of-00001.safetensors"] ?? 0) >= 3)
    let payload = recorder.values.compactMap { event -> UInt64? in
      guard case .copyingPayload(_, let downloaded, _) = event else { return nil }
      return downloaded
    }
    #expect(payload.last == result.remoteBytesToDownload)
    #expect(zip(payload, payload.dropFirst()).allSatisfy { $0.0 <= $0.1 })
    try assertNoInternalRemoteDirs(outputDir: remoteOutput)
  }

  @Test func remotePersistentServerErrorStopsAfterConfiguredAttempts() async throws {
    let snapshotDir = tmpDirForRemote("snap-retry-500")
    let remoteOutput = tmpPathForRemote("remote-retry-500")
    defer { cleanUpRemote([snapshotDir, remoteOutput]) }
    let snap = try SyntheticSnapshot.build(at: snapshotDir, seed: 0x9988_7766_5544)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snap,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false)
    FakeHFURLProtocol.failures["HEAD:model.safetensors.index.json"] = [
      .http(500),
      .http(500),
      .http(500),
    ]
    let audit = RepackAudit()

    await #expect(throws: RepackError.self) {
      _ = try await RemoteStreamingRepacker(
        options: remoteOptions(
          outputDir: remoteOutput,
          session: fakeHFSession(),
          rangeRetryAttempts: 3),
        audit: audit
      ).run()
    }

    #expect(FakeHFURLProtocol.requestCounts["HEAD:model.safetensors.index.json"] == 3)
    #expect(audit.remoteRangeRetries == 2)
    #expect(!FileManager.default.fileExists(atPath: remoteOutput))
  }

  @Test func remote404DoesNotRetry() async throws {
    let snapshotDir = tmpDirForRemote("snap-retry-404")
    let remoteOutput = tmpPathForRemote("remote-retry-404")
    defer { cleanUpRemote([snapshotDir, remoteOutput]) }
    let snap = try SyntheticSnapshot.build(at: snapshotDir, seed: 0xAA99_8877_6655)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snap,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false)
    FakeHFURLProtocol.files.removeValue(forKey: "config.json")
    let audit = RepackAudit()

    await #expect(throws: RepackError.self) {
      _ = try await RemoteStreamingRepacker(
        options: remoteOptions(outputDir: remoteOutput, session: fakeHFSession()),
        audit: audit
      ).run()
    }

    #expect(FakeHFURLProtocol.requestCounts["HEAD:config.json"] == 1)
    #expect(audit.remoteRangeRetries == 0)
    #expect(!FileManager.default.fileExists(atPath: remoteOutput))
  }

  @Test func remoteTruncatedRangeRetriesAndCleansTemp() async throws {
    let snapshotDir = tmpDirForRemote("snap-retry-truncated")
    let remoteOutput = tmpPathForRemote("remote-retry-truncated")
    defer { cleanUpRemote([snapshotDir, remoteOutput]) }
    let snap = try SyntheticSnapshot.build(at: snapshotDir, seed: 0xBBAA_9988_7766)

    resetFakeHF()
    FakeHFURLProtocol.files = try remoteFiles(
      snapshotDir: snapshotDir,
      snap: snap,
      includeRequiredTokenizer: true,
      includeOptionalTokenizer: false)
    FakeHFURLProtocol.failures["GET:model-00001-of-00001.safetensors"] = [.truncatedBody]
    let audit = RepackAudit()

    _ = try await RemoteStreamingRepacker(
      options: remoteOptions(outputDir: remoteOutput, session: fakeHFSession()),
      audit: audit
    ).run()

    #expect(audit.remoteRangeRetries == 1)
    try assertNoInternalRemoteDirs(outputDir: remoteOutput)
  }

  @Test func discardRemovesOnlyOwnedResumeFiles() throws {
    let root = tmpDirForRemote("discard")
    let output = (root as NSString).appendingPathComponent("model.gturbo")
    let paths = try RemoteInstallPaths(outputDirectory: output)
    let unrelated = (root as NSString).appendingPathComponent("keep.txt")
    defer { cleanUpRemote([root]) }

    try Posix.mkdirP(paths.partialDirectory)
    try Data("{}".utf8).write(to: URL(fileURLWithPath: paths.checkpointFile))
    try Data("keep".utf8).write(to: URL(fileURLWithPath: unrelated))

    try RemoteStreamingRepacker.discardPartial(outputDirectory: output)

    #expect(!FileManager.default.fileExists(atPath: paths.partialDirectory))
    #expect(!FileManager.default.fileExists(atPath: paths.checkpointFile))
    #expect(FileManager.default.fileExists(atPath: unrelated))
  }
}

func remoteFiles(snapshotDir: String,
                         snap: SyntheticSnapshot.Snapshot,
                         includeRequiredTokenizer: Bool,
                         includeOptionalTokenizer: Bool) throws -> [String: Data] {
    var files = [
        "config.json": try Data(contentsOf: URL(fileURLWithPath:
            (snapshotDir as NSString).appendingPathComponent("config.json"))),
        "model.safetensors.index.json": try Data(contentsOf: URL(fileURLWithPath:
            (snapshotDir as NSString).appendingPathComponent("model.safetensors.index.json"))),
        (snap.shardPath as NSString).lastPathComponent:
            try Data(contentsOf: URL(fileURLWithPath: snap.shardPath)),
    ]
    if includeRequiredTokenizer {
        files["tokenizer.json"] = remoteTokenizerJSON
        files["tokenizer_config.json"] = remoteTokenizerConfigJSON
    }
    if includeOptionalTokenizer {
        files["special_tokens_map.json"] = remoteSpecialTokensMapJSON
        files["chat_template.jinja"] = remoteChatTemplateJinja
    }
    return files
}

func resetFakeHF() {
    FakeHFURLProtocol.files = [:]
    FakeHFURLProtocol.failures = [:]
    FakeHFURLProtocol.requestCounts = [:]
    FakeHFURLProtocol.requestedRanges = [:]
    FakeHFURLProtocol.etagOverrides = [:]
    FakeHFURLProtocol.xetHashOverrides = [:]
    FakeHFURLProtocol.commit = "cc499c86a958ea7f05cffaa91c7e7243240dabbe"
}

func fakeHFSession() -> RemoteDownloadSession {
    RemoteDownloadSession(protocolClasses: [FakeHFURLProtocol.self])
}

func remoteOptions(outputDir: String,
                           session: RemoteDownloadSession,
                           rangeRetryAttempts: Int = 4,
                           resume: Bool = false,
                           overwrite: Bool = true,
                           repoID: String = "owner/model",
                           revision: String = "main",
                           rangeChunkBytes: Int = 4096,
                           copyAuditPath: String? = nil,
                           verifiedFileMemo: VerifiedFileMemo = VerifiedFileMemo(directory: nil)) -> RemoteStreamingRepackOptions {
    RemoteStreamingRepackOptions(
        repoID: repoID,
        revision: revision,
        outputDir: outputDir,
        requireKnownSource: false,
        copyAuditPath: copyAuditPath,
        rangeChunkBytes: rangeChunkBytes,
        minFreeReserveBytes: 0,
        overwrite: overwrite,
        resume: resume,
        downloadSession: session,
        baseURL: URL(string: "https://hf.test")!,
        rangeRetryAttempts: rangeRetryAttempts,
        retryBaseDelayNs: 0,
        verifiedFileMemo: verifiedFileMemo)
}

final class InstallProgressRecorder: Sendable {
    let storage = Mutex<[ModelInstallProgress]>([])
    var values: [ModelInstallProgress] { storage.withLock { $0 } }
    func append(_ value: ModelInstallProgress) { storage.withLock { $0.append(value) } }
}

func assertRemoteTokenizerFilesRecorded(outputDir: String,
                                                expectsOptionalSpecialTokens: Bool) throws {
    let tokenizerDir = (outputDir as NSString).appendingPathComponent("tokenizer")
    #expect(try Data(contentsOf: URL(fileURLWithPath:
        (tokenizerDir as NSString).appendingPathComponent("tokenizer.json"))) == remoteTokenizerJSON)
    #expect(try Data(contentsOf: URL(fileURLWithPath:
        (tokenizerDir as NSString).appendingPathComponent("tokenizer_config.json"))) == remoteTokenizerConfigJSON)
    let specialTokensPath = (tokenizerDir as NSString).appendingPathComponent("special_tokens_map.json")
    #expect(FileManager.default.fileExists(atPath: specialTokensPath) == expectsOptionalSpecialTokens)
    let chatTemplatePath = (tokenizerDir as NSString).appendingPathComponent("chat_template.jinja")
    #expect(FileManager.default.fileExists(atPath: chatTemplatePath) == expectsOptionalSpecialTokens)

    let manifestData = try Data(contentsOf: URL(fileURLWithPath:
        (outputDir as NSString).appendingPathComponent("manifest.json")))
    let manifest = try JSONSerialization.jsonObject(with: manifestData) as! [String: Any]
    let manifestFiles = manifest["files"] as! [String: Any]
    #expect(manifestFiles["tokenizer/config.json"] != nil)
    #expect(manifestFiles["tokenizer/tokenizer.json"] != nil)
    #expect(manifestFiles["tokenizer/tokenizer_config.json"] != nil)
    #expect((manifestFiles["tokenizer/special_tokens_map.json"] != nil) == expectsOptionalSpecialTokens)
    #expect((manifestFiles["tokenizer/chat_template.jinja"] != nil) == expectsOptionalSpecialTokens)

    let receiptData = try Data(contentsOf: URL(fileURLWithPath:
        (outputDir as NSString).appendingPathComponent(VerifiedInstallReceiptWriter.fileName)))
    let receipt = try JSONSerialization.jsonObject(with: receiptData) as! [String: Any]
    let receiptFiles = receipt["files"] as! [String: Any]
    #expect(receiptFiles["tokenizer/config.json"] != nil)
    #expect(receiptFiles["tokenizer/tokenizer.json"] != nil)
    #expect(receiptFiles["tokenizer/tokenizer_config.json"] != nil)
    #expect((receiptFiles["tokenizer/special_tokens_map.json"] != nil) == expectsOptionalSpecialTokens)
    #expect((receiptFiles["tokenizer/chat_template.jinja"] != nil) == expectsOptionalSpecialTokens)
}

func assertNoInternalRemoteDirs(outputDir: String) throws {
    let entries = try FileManager.default.contentsOfDirectory(atPath: outputDir)
    #expect(!entries.contains(".range-tmp"))
    #expect(!entries.contains(".remote-metadata"))
}

func tmpDirForRemote(_ tag: String) -> String {
    let path = (NSTemporaryDirectory() as NSString)
        .appendingPathComponent("tuff-remote-\(tag)-\(UUID().uuidString)")
    try? FileManager.default.removeItem(atPath: path)
    try? FileManager.default.createDirectory(atPath: path, withIntermediateDirectories: true)
    return path
}

func tmpPathForRemote(_ tag: String) -> String {
    let path = (NSTemporaryDirectory() as NSString)
        .appendingPathComponent("tuff-remote-\(tag)-\(UUID().uuidString)")
    try? FileManager.default.removeItem(atPath: path)
    return path
}

func cleanUpRemote(_ paths: [String]) {
    for path in paths {
        try? FileManager.default.removeItem(atPath: path)
        try? FileManager.default.removeItem(atPath: path + ".partial")
        try? FileManager.default.removeItem(atPath: path + ".install-state")
        try? FileManager.default.removeItem(atPath: path + ".install-state.cleanup")
        try? FileManager.default.removeItem(atPath: path + ".install.lock")
    }
}
