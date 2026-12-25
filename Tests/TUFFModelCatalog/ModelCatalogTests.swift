import Foundation
import Testing
@testable import TUFFModelCatalog

@Suite struct ModelCatalogTests {
    @Test func localPreferenceDomainsAreStableAndSeparateFromNormalPreferences() {
        let first = TUFFApplicationDirectories.preferencesSuiteName(environment:
            ["TUFF_APPLICATION_SUPPORT_ROOT": "/tmp/tuff-one"])
        #expect(first != "TUFF")
        #expect(first == TUFFApplicationDirectories.preferencesSuiteName(environment:
            ["TUFF_APPLICATION_SUPPORT_ROOT": "/tmp/tuff-one/./"]))
        #expect(first != TUFFApplicationDirectories.preferencesSuiteName(environment:
            ["TUFF_APPLICATION_SUPPORT_ROOT": "/tmp/tuff-two"]))
        #expect(TUFFApplicationDirectories.preferencesSuiteName(environment: [:]) == "TUFF")
        #expect(TUFFApplicationDirectories.preferencesSuiteName(environment:
            ["TUFF_APPLICATION_SUPPORT_ROOT": "relative"]) == "TUFF")
    }
    @Test func olderCatalogJSONLoadsWithTheCurrentMaintenancePolicy() throws {
        for model in TUFFModelCatalog.all {
            let encoded = try JSONEncoder().encode(model)
            var oldObject = try #require(JSONSerialization.jsonObject(with: encoded) as? [String: Any])
            oldObject.removeValue(forKey: "maintenanceStatus")
            let oldData = try JSONSerialization.data(withJSONObject: oldObject)
            let decoded = try JSONDecoder().decode(TUFFModelDescriptor.self, from: oldData)
            #expect(decoded == model)
        }
    }

    @Test func legacyStatusDoesNotRemoveModelsOrChangeTheirIdentity() {
        let legacy = TUFFModelCatalog.all.filter { $0.maintenanceStatus == .legacy }
        #expect(Set(legacy.map(\.id)) == [.gptOss_20B, .gptOss_120B, .minimaxM27, .bonsai2_27B,
                                           .qwen36_35B_A3B, .qwen38FlashNext,
                                           .ornith15_9B, .ornith15_35B_A3B, .ornith15_122B,
                                           .ornith15_397B, .flint40B])
        for model in legacy {
            #expect(TUFFModelCatalog.model(selector: model.selector)?.id == model.id)
            #expect(model.qualification == .qualified)
        }
        // The app and the server refuse a listed model that is not.
        #expect(TUFFModelCatalog.all.allSatisfy { $0.qualification == .qualified })
        #expect(TUFFModelCatalog.default.maintenanceStatus == .maintained)
        #expect(TUFFModelCatalog.gemma4_12B_QAT.displayName == "Gemma 4 12B QAT")
        #expect(TUFFModelCatalog.gemma4_12B_QAT.summary.contains("8-bit QAT"))
    }

    @Test func launchDefaultPrefersInstalledModels() {
        func pick(_ installed: [TUFFModelID]) -> TUFFModelID {
            TUFFModelCatalog.launchDefault { installed.contains($0.id) }.id
        }
        #expect(pick([]) == TUFFModelCatalog.default.id)
        #expect(pick([.gemma4_E4B, .gemma4_26B_A4B]) == .gemma4_26B_A4B)
        #expect(pick([.gemma4_26B_A4B, .qwen4_35B_A3B]) == .qwen4_35B_A3B)
        // A current model before a legacy one, whatever the catalog order.
        #expect(pick([.qwen36_35B_A3B, .inkling2Mini]) == .inkling2Mini)
        #expect(pick([.qwen36_35B_A3B]) == .qwen36_35B_A3B)
    }

    @Test func currentCatalogOrderAndSelectorsAreStable() {
        #expect(TUFFModelCatalog.all.map(\.selector) == [
            "gemma4-e2b", "gemma4-e4b", "gemma4-12b-qat", "gemma4", "qwen36",
            "gpt-oss-20b", "gpt-oss-120b", "minimax-m2.7", "qwen38-flash-next", "qwen4-35b", "ornith-9b", "ornith-35b", "ornith-122b", "ornith-397b", "qwen38-27b", "gemma4-heretic",
            "flint-40b", "bonsai-2-2b", "bonsai-2.5-27b", "bonsai-2-27b", "inkling-2-mini", "deepseek-v4.1-flash",
        ])
        #expect(TUFFModelCatalog.model(selector: "e2b")?.id == .gemma4_E2B)
        #expect(TUFFModelCatalog.default.id == .qwen4_35B_A3B)
        #expect(TUFFModelCatalog.model(selector: "gemma4")?.id == .gemma4_26B_A4B)
        #expect(TUFFModelCatalog.model(selector: "e4b")?.id == .gemma4_E4B)
        #expect(TUFFModelCatalog.model(selector: "12b")?.id == .gemma4_12B_QAT)
        #expect(TUFFModelCatalog.model(selector: "qwen36")?.id == .qwen36_35B_A3B)
        #expect(TUFFModelCatalog.model(selector: "gpt-oss")?.id == .gptOss_20B)
        #expect(TUFFModelCatalog.model(selector: "gpt-oss-120b")?.id == .gptOss_120B)
        #expect(TUFFModelCatalog.model(selector: "minimax")?.id == .minimaxM27)
        #expect(TUFFModelCatalog.model(selector: "flash-next")?.id == .qwen38FlashNext)
        #expect(TUFFModelCatalog.model(selector: "qwen-flash")?.id == .qwen38FlashNext)
        #expect(TUFFModelCatalog.model(selector: "unknown") == nil)
    }

    @Test func sourcesRemainPinnedAndUnique() {
        #expect(Set(TUFFModelCatalog.all.map(\.source.repoID)).count
                == TUFFModelCatalog.all.count)
        for model in TUFFModelCatalog.all {
            #expect(model.source.revision.count == 40)
            #expect(model.source.sourceIndexSHA256.count == 64)
            #expect(model.source.approximateDownloadBytes > 0)
            #expect(model.source.installedBytes > 0)
            #expect(model.installDirectoryName.hasSuffix(".gturbo"))
            #expect(TUFFModelCatalog.model(manifestModelID:
                    model.source.manifestModelID)?.id == model.id)
        }
    }
}
