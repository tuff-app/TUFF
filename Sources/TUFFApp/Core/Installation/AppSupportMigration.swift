import Foundation
import TUFFModelCatalog

/// Names of the app's Application Support directories.
public enum AppSupportMigration {
    public static let currentDirectoryName = "TUFF"
    public static let modelsDirectoryName = "Models"

    public static func applicationSupportURL(fileManager: FileManager = .default) -> URL {
        TUFFApplicationDirectories.applicationSupportURL(fileManager: fileManager)
    }
}
