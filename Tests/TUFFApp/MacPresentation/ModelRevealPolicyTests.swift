import Foundation
import Testing
@testable import TUFFMacPresentation

@Suite struct ModelRevealPolicyTests {
    @Test func installedModelDirectoryIsSelected() {
        let target = ModelRevealPolicy.target(
            forModelPath: "/Users/dev/checkout/scratch/gemma4.gturbo",
            fileExists: { $0 == "/Users/dev/checkout/scratch/gemma4.gturbo" })
        #expect(target == .selectItem(
            URL(fileURLWithPath: "/Users/dev/checkout/scratch/gemma4.gturbo",
                isDirectory: true)))
    }

    @Test func missingModelFallsBackToItsContainer() {
        let target = ModelRevealPolicy.target(
            forModelPath: "/Users/dev/checkout/scratch/gemma4.gturbo",
            fileExists: { $0 == "/Users/dev/checkout/scratch" })
        #expect(target == .openContainer(
            URL(fileURLWithPath: "/Users/dev/checkout/scratch", isDirectory: true)))
    }

    @Test func rootPathDoesNotLoopIntoItself() {
        #expect(ModelRevealPolicy.target(forModelPath: "/",
                                         fileExists: { _ in false }) == .unavailable)
    }
}
