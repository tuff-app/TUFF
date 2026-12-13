import Foundation
import TUFFModelCatalog
import TUFFRepackCore

/// `--mtp-head` and `--convert-mtp-head`: a model's multi-token prediction
/// head, installed beside it or converted from a local folder.
enum MTPHeadCommand {
    static let usage = """
      TUFFRepack --mtp-head --text-model <model.gturbo> [--model <selector>] [--dry-run]
      TUFFRepack --mtp-head --text-model <model.gturbo> --discard-partial | --remove
      TUFFRepack --convert-mtp-head --format <\(TUFFMTPHeadFormat.allCases.map(\.rawValue).joined(separator: "|"))>
                           --source <folder> --source-label <repo@revision> --out <head.safetensors>

    --mtp-head downloads the pinned upstream tensors of the model's multi-token
    prediction head and converts them into <model>.mtp/head.safetensors beside
    the model. The model is taken from --model, or from the folder name.
    --convert-mtp-head converts a local copy of the upstream files instead.
    """

    static func handles(_ values: [String]) -> Bool {
        values.contains("--mtp-head") || values.contains("--convert-mtp-head")
    }

    static func run(_ values: [String]) async -> Int32 {
        var flags = Set<String>()
        var options: [String: String] = [:]
        var index = 1
        let valued: Set<String> = ["--text-model", "--model", "--format", "--source", "--source-label", "--out"]
        while index < values.count {
            let flag = values[index]
            if flag == "--help" {
                print(usage)
                return 0
            }
            if valued.contains(flag) {
                guard index + 1 < values.count else { return fail("missing value for \(flag)", code: 2) }
                options[flag] = values[index + 1]
                index += 2
            } else if ["--mtp-head", "--convert-mtp-head", "--dry-run", "--discard-partial", "--remove"].contains(flag) {
                flags.insert(flag)
                index += 1
            } else {
                return fail("unknown argument: \(flag)\n\n\(usage)", code: 2)
            }
        }
        if flags.contains("--convert-mtp-head") {
            return await convert(options)
        }
        guard let textModel = options["--text-model"] else {
            return fail("missing required argument: --text-model\n\n\(usage)", code: 2)
        }
        let modelURL = URL(fileURLWithPath: textModel).standardizedFileURL
        if flags.contains("--discard-partial") || flags.contains("--remove") {
            do {
                if flags.contains("--remove") {
                    try MTPHeadInstaller.removeInstalled(textModelDirectory: modelURL)
                    print("Removed multi-token prediction head for \(modelURL.path)")
                } else {
                    try MTPHeadInstaller.discardPartial(textModelDirectory: modelURL)
                    print("Discarded saved head download for \(modelURL.path)")
                }
                return 0
            } catch {
                return fail("\(error)", code: 1)
            }
        }
        let descriptor = options["--model"].flatMap(TUFFModelCatalog.model(selector:))
            ?? TUFFModelCatalog.all.first { $0.installDirectoryName == modelURL.lastPathComponent }
        guard let descriptor else {
            return fail("cannot tell which model \(modelURL.lastPathComponent) is; pass --model", code: 2)
        }
        guard let source = descriptor.mtpHead else {
            return fail("\(descriptor.displayName) has no multi-token prediction head", code: 2)
        }
        if flags.contains("--dry-run") {
            print("\(descriptor.displayName): \(source.repoID)@\(source.revision) (\(source.format.rawValue))")
            print("Download about \(source.approximateDownloadBytes) bytes; head \(source.installedBytes) bytes")
            print("Head: \((try? MTPHeadLocation.headFile(forTextModel: modelURL).path) ?? "unavailable")")
            return 0
        }
        do {
            let reporter = InstallProgressReporter()
            let directory = try await MTPHeadInstaller(options: MTPHeadInstallOptions(
                source: source, textModelDirectory: modelURL,
                token: ProcessInfo.processInfo.environment["HF_TOKEN"])).run { reporter($0) }
            print("Installed multi-token prediction head for \(descriptor.displayName)")
            print("Source revision: \(source.revision)")
            print("Head: \(directory.appendingPathComponent(MTPHeadConverter.headFileName).path)")
            return 0
        } catch {
            return fail("mtp head install failed: \(error)", code: 1)
        }
    }

    private static func convert(_ options: [String: String]) async -> Int32 {
        guard let formatName = options["--format"], let format = TUFFMTPHeadFormat(rawValue: formatName),
              let source = options["--source"], let label = options["--source-label"],
              let out = options["--out"] else {
            return fail("--convert-mtp-head needs --format, --source, --source-label and --out\n\n\(usage)", code: 2)
        }
        do {
            let folder = MTPFolderSourceReader(directory: URL(fileURLWithPath: source, isDirectory: true))
            let metadata = try await MTPHeadConverter.loadMetadata(format: format, fetcher: folder)
            let plan = try MTPHeadConverter.plan(format: format, metadata: metadata, sourceLabel: label)
            let started = Date()
            try MTPHeadConverter.convert(plan: plan, reader: folder, outputPath: out)
            print("Wrote \(out): \(plan.fileSize) bytes from \(plan.sourceBytes) source bytes in "
                + String(format: "%.1f s", Date().timeIntervalSince(started)))
            return 0
        } catch {
            return fail("convert failed: \(error)", code: 1)
        }
    }

    private static func fail(_ message: String, code: Int32) -> Int32 {
        FileHandle.standardError.write(Data((message + "\n").utf8))
        return code
    }
}
