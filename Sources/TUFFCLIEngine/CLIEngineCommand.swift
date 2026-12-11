import TUFFCLIArguments
import Darwin
import Foundation

/// The `TUFFCLI` executable, callable from any binary that links the CLI.
public enum CLIEngineCommand {
    // Keep the cancellable task off the top-level executor so the blocking
    // signal bridge cannot prevent it from starting.
    private final class RunBox: @unchecked Sendable {
        var code: Int32 = 0
        var task: Task<Void, Never>?
    }

    public static func drive(_ args: Args) -> Int32 {
        let box = RunBox()
        let sem = DispatchSemaphore(value: 0)
        box.task = Task(priority: .userInitiated) {
            let result = await run(args: args)
            box.code = result.exitCode
            sem.signal()
        }

        signal(SIGINT, SIG_IGN)
        let sigintSource = DispatchSource.makeSignalSource(signal: SIGINT, queue: .global())
        sigintSource.setEventHandler { box.task?.cancel() }
        sigintSource.resume()

        sem.wait()
        return box.code
    }
}
