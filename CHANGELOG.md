# Changelog

## 2026-12-02

- Put Organize navigation, grouping progress, and results in one compact toolbar. Move display controls and secondary selection actions into menus.
- Regroup one active folder or all selected folders from Advanced with the current algorithms. Keep tag filters scoped to the Tags workflow and report an unavailable grouping folder without switching the target.

- Share one responsive row for workspace tabs and photo-folder controls.

- Keep Advanced grouping controls and progress available with the options sidebar closed. Show source photos before results and refresh model readiness after preset changes.

- Size Basic photo groups using readable inputs and leave weak matches ungrouped. Recheck only the submitted photos and report their results in Organize and Jobs.
- Continue pending grouping with an approved model download or a compatible installed model. Show grouping stages and cancellation beside the photo grid.

- Move smart albums to Search → Saved searches. Apply the available selected folders when loading saved queries.
- Show Search index coverage and recovery actions beside results.
- Put Timeline parsing under Date rules and refresh indexed capture time after editing a photo.

- Apply folder additions, removals, and replacements through one shared manager after the first folder. Show discovery and indexing counts separately.
- Detect unavailable folders while the app is open. Cancel affected jobs, clear stale views, and rediscover folders when they return.

- Add editable Custom RAM, CPU, job, thumbnail and embedding checkpoint budgets and a Linux hard RAM launch option.

- Show a top-bar badge for Small machine, Low memory, and Maximum speed, with a shortcut to Performance settings.

- Add Small machine CPU-only settings, paged Library browsing, bounded thumbnail work, and smaller grouping and face pipelines. Track the 10,000-photo qualification separately.

- Keep People’s face actions in their menu so they do not open as separate windows on startup or when leaving Review.
- Add a folder directly from the workspace header. Share the search field and its album action across Library views.
- Simplify People to People, Review and Find. The home action follows saved unnamed faces and scan progress. Review opens a group naming pass over saved embeddings.
- Put grouping settings under Options and offer single-group tagging and descriptions. Resource-constrained runs can use a one-time CPU choice.
- Separate selected-group and all-group Trash previews and show the destination for batch and Inspector edits.
- Show model acquisition progress in the workspace that uses the download.

- Compact People navigation and Detect faces. Scan progress shares a row with Stop scan, and the panel toggle sits beside the results filter.
- Fix oversized face regions and misaligned face crops for SCRFD models that already report distances in pixels. The next approved scan refreshes affected photos that have no saved review decisions.
- Add opt-in face scans per photo folder with stop, continue, model setup, and background refresh.
- Save face names in People by default and offer an explicit JPEG or XMP export preview.
- Reconnect saved People libraries with photo-folder mappings, model matching, and recoverable replacement.

- Show a dedicated progress bar in Settings while a model downloads.
- Move Basic and Advanced beside the Organize tabs and show concise grouping status in the gallery toolbar.
- Restore photo tile heights when section headers move so expanded thumbnails stay within their rows.

## 2026-12-01

Baseline revision `45c2a06` includes the staged Roots drawer and a dedicated CUDA source launcher.

- Fixed a PyQt check-state conversion that prevented checking and unchecking source folders. The regression test exercises staged changes and Apply.
- Made the dedicated CUDA launcher expose the installed NVRTC library to CuPy so cuML HDBSCAN can compile kernels. The NVMe checkout's existing CUDA environment was reconnected to Python 3.12.13 on the same drive.
- Verified 14 focused UI and packaging tests plus the Torch, ONNX Runtime, and cuML HDBSCAN smoke checks on an RTX 4090.

- Added shared folder discovery, automatic metadata indexing, folder status and index controls, and an All Photos landing view.
- Grouped People around Browse, Review & Name, Find, and Manage. Simplified duplicate search and linked completed duplicate Trash operations to their recovery entries.
- Read the saved safety preference as a boolean and finish application shutdown after a deferred window close.
- Show model and runtime blockers in Organize and People with direct Settings and retry actions.
- Highlight missing models and unavailable workflows in bold red.
- Report completed empty grouping, duplicate, and burst scans explicitly. Keep incomplete Library index status visible after the last job exits.
- Open the first photo folder directly in Library and help locate saved folders that become unavailable.
- Retain grouping requests during explicit SigLIP setup. Verify existing SigLIP weights and import them from a local Hugging Face cache.
- Clarify Library results, People review, photo edit destinations, duplicate evidence, and selected file scope. Add manual descriptions from photo groups.
- Show recent recoverable operations in Tools. Add result and recovery actions to supported Jobs and keep workspace progress with its originating task.
