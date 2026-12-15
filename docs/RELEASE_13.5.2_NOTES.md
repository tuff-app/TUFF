# TUFF 13.5.2

- Auto keeps its calibration across updates. Before, every update threw away what Auto had learned, so each model ran its 15 second calibration again the first time you loaded it. Now calibration only runs again when something that changes the result changes: the model, your Mac, the disk the model is on, the macOS version, or a new major engine version.
- The app, `tuff prompt` and `tuff serve` now share what Auto learns about a model.

Because the way calibrations are saved changed, each model calibrates one more time after this update. After that, updates keep it.

This is an app-only update. The engines stay on 13.5.1.
