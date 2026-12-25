import Foundation
import Testing
import TUFFModelCatalog
@testable import TUFFRepackCore

// Nested in RemotePayloadCopyTests, which runs every suite that shares
// FakeHFURLProtocol's counters one at a time.
extension RemotePayloadCopyTests {
    @Suite(.serialized) struct MTPHeadInstallerTests {
        static let source = TUFFMTPHeadSource(
            repoID: MTPHeadFixtures.gemmaRepo, revision: MTPHeadFixtures.commit, format: .gemma4Drafter,
            approximateDownloadBytes: 6_000, installedBytes: 6_108)

        /// A models folder holding `test.gturbo`.
        static func modelFolder() throws -> (root: URL, model: URL) {
            let root = MTPHeadFixtures.temporaryDirectory("models")
            let model = root.appendingPathComponent("test.gturbo", isDirectory: true)
            try FileManager.default.createDirectory(at: model, withIntermediateDirectories: true)
            return (root, model)
        }

        static func options(_ model: URL, source: TUFFMTPHeadSource = source, chunkBytes: Int = 1_024,
                            reserve: UInt64 = 0, attempts: Int = 1) -> MTPHeadInstallOptions {
            MTPHeadInstallOptions(source: source, textModelDirectory: model, minFreeReserveBytes: reserve,
                                  chunkBytes: chunkBytes, concurrentRanges: 1, downloadSession: fakeHFSession(),
                                  baseURL: URL(string: "https://hf.test")!,
                                  retryPolicy: RemoteRetryPolicy(attempts: attempts, baseDelayNs: 1_000,
                                                                 maxDelayNs: 1_000))
        }

        static func serveGemma() {
            resetFakeHF()
            FakeHFURLProtocol.commit = MTPHeadFixtures.commit
            FakeHFURLProtocol.files = MTPHeadFixtures.gemmaFiles()
        }

        @Test func locationIsBesideTheModel() throws {
            let model = URL(fileURLWithPath: "/Volumes/Other/TUFF/qwen38-27b.gturbo")
            #expect(try MTPHeadLocation.directory(forTextModel: model).path == "/Volumes/Other/TUFF/qwen38-27b.mtp")
            #expect(try MTPHeadLocation.headFile(forTextModel: model).lastPathComponent == "head.safetensors")
            #expect(throws: RepackError.self) {
                _ = try MTPHeadLocation.directory(forTextModel: URL(fileURLWithPath: "/tmp/model"))
            }
        }

        @Test func installsConvertsAndMovesIntoPlace() async throws {
            Self.serveGemma()
            let (root, model) = try Self.modelFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .missing)

            let installed = try await MTPHeadInstaller(options: Self.options(model)).run()
            #expect(installed.lastPathComponent == "test.mtp")
            let head = installed.appendingPathComponent("head.safetensors").path
            #expect(try Sha256Stream.hashFile(path: head, tileBytes: 1 << 16, noFollow: true)
                == MTPHeadConverterTests.gemmaHeadSHA)
            let receipt = try JSONDecoder().decode(MTPHeadInstallReceipt.self, from: Data(
                contentsOf: installed.appendingPathComponent(MTPHeadInstallReceipt.fileName)))
            #expect(receipt.sha256 == MTPHeadConverterTests.gemmaHeadSHA)
            #expect(receipt.revision == MTPHeadFixtures.commit)
            #expect(try FileManager.default.contentsOfDirectory(atPath: installed.path).sorted()
                == ["head.safetensors", "install.json"])
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .installed)
            #expect(!FileManager.default.fileExists(atPath: installed.path + ".partial"))
            #expect(!FileManager.default.fileExists(atPath: installed.path + ".resume.json"))

            // Only header bytes and the needed tensors were requested: never the
            // whole file, and nothing past the ranges the plan named.
            #expect(FakeHFURLProtocol.requestedRanges["model.safetensors"]?.allSatisfy { $0.hasPrefix("bytes=") } == true)

            // A second run replaces the head in place.
            try await MTPHeadInstaller(options: Self.options(model)).run()
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .installed)
        }

        /// Through the installer, from the shards an index names.
        @Test func installsTheDeepSeekHead() async throws {
            resetFakeHF()
            FakeHFURLProtocol.commit = MTPHeadFixtures.commit
            FakeHFURLProtocol.files = try MTPHeadFixtures.deepseekFiles().files
            let (root, model) = try Self.modelFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            let source = TUFFMTPHeadSource(
                repoID: "mlx-community/deepseek-test", revision: MTPHeadFixtures.commit, format: .deepseekDSpark,
                approximateDownloadBytes: 13_000, installedBytes: 51_000)
            let installed = try await MTPHeadInstaller(options: Self.options(model, source: source)).run()
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: source) == .installed)
            let head = try Data(contentsOf: installed.appendingPathComponent("head.safetensors"))
            #expect(head.range(of: Data("tuff-deepseek-dspark".utf8)) != nil)
        }

        @Test func resumesFromCompletedRanges() async throws {
            Self.serveGemma()
            let (root, model) = try Self.modelFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            // Two header reads, two ranges, then the connection fails for good.
            FakeHFURLProtocol.failures["GET:model.safetensors"] =
                [.pass, .pass, .pass, .pass] + Array(repeating: .url(.badURL), count: 8)
            await #expect(throws: (any Error).self) {
                try await MTPHeadInstaller(options: Self.options(model)).run()
            }
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .partial)
            let partial = root.appendingPathComponent("test.mtp.partial/source")
            let kept = try FileManager.default.contentsOfDirectory(atPath: partial.path).filter { $0.hasSuffix(".bin") }
            #expect(kept.count == 2)

            FakeHFURLProtocol.failures = [:]
            FakeHFURLProtocol.requestCounts = [:]
            try await MTPHeadInstaller(options: Self.options(model)).run()
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .installed)
            let total = MTPHeadInstaller.split(try await Self.plan().sourceRanges, chunkBytes: 1_024).count
            // Header reads again, and only the ranges not kept.
            #expect(FakeHFURLProtocol.requestCounts["GET:model.safetensors"] == 2 + total - 2)
            #expect(try Sha256Stream.hashFile(path: root.appendingPathComponent("test.mtp/head.safetensors").path,
                                              tileBytes: 1 << 16, noFollow: true) == MTPHeadConverterTests.gemmaHeadSHA)
        }

        static func plan() async throws -> MTPHeadConversionPlan {
            let directory = MTPHeadFixtures.temporaryDirectory("plan")
            defer { try? FileManager.default.removeItem(at: directory) }
            try MTPHeadFixtures.write(MTPHeadFixtures.gemmaFiles(), to: directory)
            let metadata = try await MTPHeadConverter.loadMetadata(
                format: .gemma4Drafter, fetcher: MTPFolderSourceReader(directory: directory))
            return try MTPHeadConverter.plan(format: .gemma4Drafter, metadata: metadata, sourceLabel: "x")
        }

        @Test func rejectsADifferentCommit() async throws {
            Self.serveGemma()
            FakeHFURLProtocol.commit = String(repeating: "b", count: 40)
            let (root, model) = try Self.modelFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            await #expect(throws: RepackError.self) {
                try await MTPHeadInstaller(options: Self.options(model)).run()
            }
            #expect(!FileManager.default.fileExists(atPath: root.appendingPathComponent("test.mtp").path))
            // Nothing past the headers was downloaded.
            #expect((FakeHFURLProtocol.requestCounts["GET:model.safetensors"] ?? 0) <= 2)
        }

        @Test func checksFreeSpaceBeforeDownloading() async throws {
            Self.serveGemma()
            let (root, model) = try Self.modelFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            await #expect(throws: RepackError.self) {
                try await MTPHeadInstaller(options: Self.options(model, reserve: UInt64.max / 2)).run()
            }
            #expect((FakeHFURLProtocol.requestCounts["GET:model.safetensors"] ?? 0) <= 2)
            #expect(!FileManager.default.fileExists(atPath: root.appendingPathComponent("test.mtp").path))
        }

        @Test func statusAndRemoval() throws {
            let (root, model) = try Self.modelFolder()
            defer { try? FileManager.default.removeItem(at: root) }
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: nil) == .unavailable)
            #expect(MTPHeadInstaller.status(textModelDirectory: root.appendingPathComponent("plain"),
                                            source: Self.source) == .unavailable)
            // Removing a head that is not there is fine.
            try MTPHeadInstaller.removeInstalled(textModelDirectory: model)

            let head = root.appendingPathComponent("test.mtp")
            try FileManager.default.createDirectory(at: root.appendingPathComponent("test.mtp.partial"),
                                                    withIntermediateDirectories: true)
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .partial)
            try MTPHeadInstaller.discardPartial(textModelDirectory: model)
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .missing)

            try FileManager.default.createDirectory(at: head, withIntermediateDirectories: true)
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .missing)
            try Data("x".utf8).write(to: head.appendingPathComponent("head.safetensors"))
            try Data("{}".utf8).write(to: root.appendingPathComponent("test.mtp.resume.json"))
            #expect(MTPHeadInstaller.status(textModelDirectory: model, source: Self.source) == .installed)

            try MTPHeadInstaller.removeInstalled(textModelDirectory: model)
            // The empty lock file stays, as every installer's does.
            let left = try FileManager.default.contentsOfDirectory(atPath: root.path)
            #expect(Set(left) == ["test.gturbo", "test.mtp.install.lock"])
        }

        @Test func splitCapsEachRange() {
            let ranges = [MTPSourceRange(file: "a", offset: 10, length: 2_500),
                          MTPSourceRange(file: "b", offset: 0, length: 1_000)]
            let split = MTPHeadInstaller.split(ranges, chunkBytes: 1_000)
            #expect(split == [
                MTPSourceRange(file: "a", offset: 10, length: 1_000),
                MTPSourceRange(file: "a", offset: 1_010, length: 1_000),
                MTPSourceRange(file: "a", offset: 2_010, length: 500),
                MTPSourceRange(file: "b", offset: 0, length: 1_000),
            ])
        }

        @Test func chunkReaderReadsAcrossRangeFiles() throws {
            let directory = MTPHeadFixtures.temporaryDirectory("chunks")
            defer { try? FileManager.default.removeItem(at: directory) }
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            let bytes = (0..<300).map { UInt8($0 % 251) }
            let chunks = MTPHeadInstaller.split([MTPSourceRange(file: "f", offset: 100, length: 300)], chunkBytes: 128)
            for (index, chunk) in chunks.enumerated() {
                let start = Int(chunk.offset - 100)
                try Data(bytes[start..<start + Int(chunk.length)])
                    .write(to: URL(fileURLWithPath: MTPHeadInstaller.chunkPath(directory.path, index)))
            }
            let reader = try MTPChunkCacheReader(directory: directory.path, chunks: chunks)
            var out = [UInt8](repeating: 0, count: 200)
            try out.withUnsafeMutableBytes { try reader.read(file: "f", offset: 150, count: 200, into: $0.baseAddress!) }
            #expect(out == Array(bytes[50..<250]))
            #expect(throws: RepackError.self) {
                try out.withUnsafeMutableBytes { try reader.read(file: "f", offset: 350, count: 100, into: $0.baseAddress!) }
            }
            #expect(throws: RepackError.self) {
                try out.withUnsafeMutableBytes { try reader.read(file: "g", offset: 100, count: 10, into: $0.baseAddress!) }
            }
        }

        @Test func catalogPinsOnlyTheCurrentMTPModels() {
            let withHeads = Set(TUFFModelCatalog.all.filter { $0.mtpHead != nil }.map(\.id))
            #expect(withHeads == [.gemma4_E2B, .gemma4_E4B, .gemma4_12B_QAT, .gemma4_26B_A4B,
                                  .gemma4_26B_Heretic, .qwen38_27B, .qwen4_35B_A3B, .deepseekV41Flash])
            for descriptor in TUFFModelCatalog.all {
                guard let head = descriptor.mtpHead else { continue }
                #expect(head.revision.count == 40)
                #expect(head.installedBytes > 0 && head.approximateDownloadBytes > head.installedBytes)
            }
        }
    }
}
