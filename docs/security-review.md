# Mouse Pose Suite security review and fixes

December 16, 2026. This report covers the local changes based on `ca423c2`. Anyone using an earlier release should check which protections their copy includes.

**Only open models from sources you trust.** The suite checks the published model at its designated location. It also permits independent researchers to use their own models. A successful load does not establish who created a model, whether it is safe, or whether its predictions are accurate.

## 1. Model loading carries high risk with untrusted files

### Why selecting a model can be enough

A PyTorch checkpoint (`.pt`) can contain both numeric weights and instructions for rebuilding Python objects. Rebuilding those objects is called deserialization. The previous loader could perform unrestricted deserialization. A malicious checkpoint could cause Python to run code with the same permissions as the person running the suite. This can happen while opening the model, before anyone starts tracking a video.

The previous compatibility code registered two known model classes. That registration helps a restricted loader recognize those classes. It did not require the loader to use restricted mode. Ultralytics could also try to install a missing Python package during loading. These are separate behaviors, so the fix addresses both.

### What happens when someone sends you a model

| File you select | Check performed by the updated suite | What you should do |
| --- | --- | --- |
| Official file at `MouseTrackerV1/best.pt` | The suite compares the file's SHA-256 fingerprint with the value in the code. A mismatch stops loading. | If rejected, obtain a fresh copy from the official release and check the version. |
| A custom checkpoint, even one named `best.pt` in another folder | The restricted PyTorch loader applies. There is no automatic check against a trusted publisher or a list of approved custom files. | Verify the provider and fingerprint independently before selecting it. |
| A model from an unknown sender or an unverifiable download | A compatible file may load successfully. The suite cannot infer its origin from the filename or contents. | Leave it unopened. Request a verifiable source or use the official model. |
| Another format such as ONNX or TensorRT | These use different loading mechanisms. PyTorch's restricted deserialization does not cover them. | Apply the same source verification rule to every model format. |

For example, if a collaborator sends a checkpoint and its checksum in the same email, a match tells you the file agrees with the email. Anyone who can replace both can supply a matching pair. Confirm the expected fingerprint through a trusted channel, such as the lab's authenticated release page or a separate conversation with the researcher who trained it.

### How to verify a checkpoint before opening it

From the repository root, run the appropriate command. For a third-party model, substitute its actual path and use the publisher's independently confirmed fingerprint.

**macOS**

```sh
shasum -a 256 MouseTrackerV1/best.pt
```

**Linux**

```sh
sha256sum MouseTrackerV1/best.pt
```

**Windows PowerShell**

```powershell
Get-FileHash -Algorithm SHA256 -LiteralPath .\MouseTrackerV1\best.pt
```

Compare all 64 hexadecimal characters. Letter case does not matter. The [model record](model/README.md) gives this value for the [v0.3.0 model](https://github.com/MatthewA570/mouse-pose-suite/releases/tag/v0.3.0).

```text
fa5843c4f91d083282b29e118fbeec92d44ee39eeebde9b9b40aa5b6af3737c6
```

If a fingerprint differs, stop. Moving the file to another directory can change which checks apply without changing the file. Never move a rejected release file to get around a mismatch. If restricted loading rejects a custom model, ask its author for a compatible export. Keep the safeguards enabled.

### What changed in the code

[The shared loader](../MouseTrackerV1/mouse_pose_suite/common/torch_compat.py) now serves Tracker, Batch Predict workers, training, evaluation and comparison scripts. It requires a local file, so a missing model name no longer starts a download through these entry points. Training expects a local `yolo26x-pose.pt` in the working directory.

Before importing Ultralytics, the loader sets `ULTRALYTICS_SAFE_LOAD=1` and `YOLO_AUTOINSTALL=0`. It checks that restricted loading is supported and active and package auto-installation is disabled. If the checks fail, it stops. This catches incompatible installations and processes that imported Ultralytics earlier with unsafe defaults. The checks depend on Ultralytics internals and should be retested when upgrading.

The release fingerprint check also applies to paths pointing to the same file. A separate copy elsewhere follows the custom model policy. The fingerprint is only as trustworthy as the installed code containing it. Release maintainers should update the code and model record together when replacing the official model.

### What remains unresolved for an open-source project

Anyone can distribute a modified version of the application or a model trained independently. The protections described here apply to this code. They cannot govern other distributions. Even in this version, a third-party model can load without a publisher check. Restricted loading limits which Python objects may be reconstructed. It cannot rule out excessive memory use, parser defects or misleading scientific results. Validate predictions against labeled examples before relying on a new model.

**Recommended next step, not implemented** — Show the model's path and hash before first use, distinguish a verified release from an unverified custom file, and default to cancel for unknown files. Labs that require enforcement could maintain a list of independently approved hashes and reject every other model before loading. A warning alone cannot authenticate a file.

See [PyTorch's restricted loading limitations](https://docs.pytorch.org/docs/main/notes/serialization.html#weights-only-security) and [Ultralytics checkpoint loading](https://docs.ultralytics.com/reference/nn/tasks/#ultralytics.nn.tasks.torch_safe_load).

## 2. Shared annotation projects could expose local files

**High risk when opening projects from others.** Annotation records specify an image filename. The editor, merge tool and export workflows joined that value to the frames directory. An absolute path or parent-directory reference could point elsewhere. The viewer tried to decode the target as an image. Merge could copy its bytes into a dataset, which could then be shared unintentionally. Opening a project alone did not automatically transmit those files.

[Annotation handling](../MouseTrackerV1/mouse_pose_suite/tools/label_editor/mujan_io.py) now requires a single filename when supplied, checks alternate field names, and rejects path separators, drive syntax and invalid control characters. Project loading and merging check resolved paths for links. EPM preparation uses the shared frame check before hashing. A hash supplied by the project itself cannot establish that the project has permission to read a file.

Keep the actual frame files inside the project's frames folder. Linked datasets may need to be copied into place. Use a private working directory so another process cannot replace a path between validation and use.

## 3. A small CSV could trigger a large memory allocation

**Medium risk.** The [Zone CSV preview](../MouseTrackerV1/mouse_pose_suite/tools/zone_csv/view.py) reserves arrays for positions, detections, labels and optional keypoints. Previously the largest frame index could set their size even when the CSV contained very few rows. A single outlier could exhaust memory.

The preview now rejects ranges requiring more than one million additional slots beyond the number of accepted rows, before allocating the arrays. Older clips sometimes retain frame numbers from the original recording. The allowance preserves those offsets. This is a compatibility limit, not a total memory budget. Large CSV files still consume memory, and unusually sparse legitimate tracks may need clip-relative indices.

## 4. Spreadsheets could interpret exported text as formulas

**Medium risk when opening exports in spreadsheet software.** Zone names, filenames, error messages and imported columns can contain text that spreadsheet applications interpret as a formula. Quoting a CSV field preserves its boundaries but does not reliably force text interpretation.

[The CSV helper](../MouseTrackerV1/mouse_pose_suite/common/pose_csv.py) prefixes potentially active text with an apostrophe in the affected Tracker, Zone CSV and arena outputs. It preserves signed numeric readings and the original zone layout metadata. Some readers display the apostrophe literally. Import unfamiliar CSVs with text columns explicitly typed as text. Spreadsheet behavior varies, especially after resaving. See [OWASP's CSV injection guidance](https://owasp.org/www-community/attacks/CSV_Injection).

## 5. Dependency and test environment findings

**Reproducibility concern.** Unbounded versions alone did not establish an exploitable dependency. The [requirements file](../MouseTrackerV1/mouse_pose_suite/requirements.txt) now declares PyYAML directly and requires Torch 2.6 or later and Ultralytics 8.4.123 or later. These are minimum versions. The [constraints file](../constraints.txt) pins the complete Python 3.12 package set, and the scheduled monitoring workflow audits the installed packages.

The audit environment loaded a Dash pytest plugin that imports a function missing from its installed Werkzeug version. That prevented test collection. Disabling third-party plugin autoload allowed the suite to run without changing shared packages. Dash is outside the suite's declared runtime dependencies.

## 6. Temporary files and linked export destinations

**Low risk, higher in shared writable folders.** Arena summaries used a predictable temporary filename. Existing links could redirect writes, and interrupted direct writes could leave incomplete manifests. Dataset Merge and Quality Check had different overwrite behavior. Only Dataset Merge has an explicit option to allow existing output.

[Shared file helpers](../MouseTrackerV1/mouse_pose_suite/common/files.py) create a unique temporary file in the destination directory, flush it and replace the final text file after a successful write. The affected summaries, annotations, split lists, labels and dataset YAML use this pattern. Image export paths also receive link checks. Replacement protects each text file individually. A failed export can still leave a partially populated dataset. Check the output before publishing it.

## Additional data integrity fixes

- **Annotation loss.** Failed reads could become empty records and later overwrite the source. Invalid JSON or malformed record lists now stop loading.
- **Resized boxes.** Dataset Merge now scales bounding boxes along with keypoints, using the actual horizontal and vertical resize factors.
- **Label collisions.** Quality Check checks both the image and label paths before choosing an output name. Two images with the same stem and different extensions now receive distinct labels.
- **Failed image writes.** Merge checks whether OpenCV saved a resized frame and stops on failure before adding that frame to the manifest.

## Verification and limits

The local run passed 86 tests, including 12 new cases. The released model matched its published hash and completed a CPU prediction on a synthetic image with Ultralytics 8.4.123 and 8.4.152. This verified loading and a nine-keypoint model configuration. Scientific accuracy requires separate evaluation.

To repeat the test run from the repository root in an environment with pytest and the suite dependencies installed, use the following macOS or Linux commands.

```sh
cd MouseTrackerV1
QT_QPA_PLATFORM=offscreen PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest -q
```

Ruff syntax and undefined-name checks passed. The security rule set still reported 69 warnings outside tests, down from 71 on the base revision. These counts describe lint findings, not confirmed vulnerabilities. The review did not include a CVE database scan, GPU training, exhaustive desktop testing or security certification of third-party models.
