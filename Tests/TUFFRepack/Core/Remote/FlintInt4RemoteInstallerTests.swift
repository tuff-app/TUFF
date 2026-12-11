import Foundation
import Testing
@testable import TUFFRepackCore

@Suite(.serialized) struct FlintInt4RemoteInstallerTests {
    @Test func rejectsDifferentResolvedCommitBeforeDownloading() async throws {
        resetFakeHF()
        FakeHFURLProtocol.commit = String(repeating: "b", count: 40)
        FakeHFURLProtocol.files["flint-int4.json"] = Data("{}".utf8)
        let output = URL(fileURLWithPath: tmpPathForRemote("flint-int4-wrong-commit"))
        defer { cleanUpRemote([output.path, output.path + ".partial", output.path + ".install.lock"]) }
        await #expect(throws: RepackError.self) {
            _ = try await FlintInt4RemoteInstaller.install(outputDirectory: output,
                baseURL: URL(string: "https://hf.test")!, downloadSession: fakeHFSession())
        }
        #expect(FakeHFURLProtocol.requestCounts["GET:flint-int4.json"] == nil)
        #expect(FakeHFURLProtocol.requestCounts.keys.allSatisfy { !$0.contains("model-0000") })
        #expect(!FileManager.default.fileExists(atPath: output.path))
    }

    @Test func rejectsUnpinnedManifestContent() async throws {
        resetFakeHF()
        FakeHFURLProtocol.commit = FlintInt4RemoteInstaller.revision
        FakeHFURLProtocol.files["flint-int4.json"] = Data("{\"checkpoint_files\":{}}".utf8)
        let output = URL(fileURLWithPath: tmpPathForRemote("flint-int4-wrong-manifest"))
        defer { cleanUpRemote([output.path, output.path + ".partial", output.path + ".install.lock"]) }
        await #expect(throws: RepackError.self) {
            _ = try await FlintInt4RemoteInstaller.install(outputDirectory: output,
                baseURL: URL(string: "https://hf.test")!, downloadSession: fakeHFSession())
        }
        #expect(FakeHFURLProtocol.requestCounts.keys.allSatisfy { !$0.contains("model-0000") })
        #expect(!FileManager.default.fileExists(atPath: output.path))
    }

    @Test func sidecarPinsRejectChangedContentAndCoverAllFiles() throws {
        let path = tmpPathForRemote("flint-int4-sidecar")
        defer { cleanUpRemote([path]) }
        try Data("changed".utf8).write(to: URL(fileURLWithPath: path))
        for digest in RemoteStreamingRepacker.flintInt4SidecarHashes.values {
            #expect(throws: RepackError.self) {
                try RemoteStreamingRepacker.verifyPinnedSidecar(path: path, sha256: digest)
            }
        }
        #expect(Set(RemoteStreamingRepacker.flintInt4SidecarHashes.keys) ==
                Set(["tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "chat_template.jinja"]))
        #expect(RemoteStreamingRepacker.pinnedSidecars[FlintInt4RemoteInstaller.repoID] != nil)
    }
}
