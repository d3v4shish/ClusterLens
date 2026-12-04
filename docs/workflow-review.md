# ClusterLens workflow review

## Priorities

Fix file safety before simplifying the screens. A disposable Duplicate Review replay moved a replacement file that arrived after preview, omitted a missing-file failure from its summary, and reported only “Cancelled” after a file moved. Bind previews to the reviewed file versions, recheck keepers and destinations before mutation, and give the workspace, Jobs, and Recovery the same committed and skipped counts.

| Workflow | Remaining friction | Proposed improvement |
| --- | --- | --- |
| Opening | Folder discovery, maintenance, and GPU checks compete for attention. | Make browsing or folder selection the first usable action. Put setup notices beside their feature and move previous-crash reporting into a dismissible notice. |
| Photo folders | Immediate Add and staged Manage use different interactions. The status tab clips at 200% text in a narrow drawer. | Use a full-width narrow-window manager with per-folder counts and Locate, Retry, or Resume. Keep explicit Apply for bulk scope changes. |
| Library and saved searches | Recent photos can appear in All Photos before indexed search finds them. | Implemented index coverage and recovery actions by the results. Existing albums appear under Saved searches with separate save and update actions. Results follow both the saved and currently available scopes. |
| Timeline | Date controls compete with photo browsing. | Put date source and parsing under Date rules. Refresh the edited photo’s catalog row when a capture-time correction is saved. |
| Organize | A small selection could inherit a manual count of 12, and result counts could include photos outside the selection. | Basic sizes groups from readable photos, offers model recovery and cancellation, and reports counts for the submitted photos. |
| Tags and Descriptions | Provider settings precede manual descriptions. Tag changes can apply to one group or the full library. | Lead with the selected group. Show the affected photo count for global changes and put provider setup under a disclosure. |
| People scan | The primary action alternates between scan, review, and browsing. First-scan approval also enables automatic updates. | Show scan and saved-face state separately per folder. Offer automatic updates separately from a one-time scan while honoring prior approvals. |
| People review | Single-face review can show the entire ungrouped row, and Undo is in Options. | Show the current item, Name and next, Skip, and valid Undo together. Keep deselected faces in the unnamed queue. |
| People Find and reconnect | Find can display stale Detect results. Reconnecting a saved library exposes folder and model details at once. | Use explicit Photo and Saved person query modes. Reconnect in three steps with a reuse preview. |
| Duplicate review | Paused indexing can block scanning without a direct action. Preview paths can become stale. | Offer Resume or Review ready folders only. Revalidate checked candidates and every relevant keeper before Trash. |
| Batch and Inspector | Batch targets can default to visible photos. Metadata and names have several destinations. | Require an explicit all-results choice and show each operation's file scope and write destination. |
| Jobs and Recovery | Footer feedback can vanish on navigation, and partial cancellation can hide committed changes. | Keep progress and terminal outcomes in Jobs, with workspace shortcuts and direct recovery links. |

## Opening the app

The launcher selects an installed CUDA environment when present. Qt then activates an existing instance for the same Data Home or opens a window. A new profile lands in Library, and returning profiles restore their last workspace and selected folders. Discovery publishes files before metadata indexing finishes. Deferred maintenance reconciles interrupted file operations and model storage before readiness checks. Previously approved automatic face scans may start after discovery and readiness.

The GPU environment can fail before Qt opens, at which point the launcher currently has no retry. Auto compute can fall back to CPU inside the app. Explicit CUDA should continue to report when its requirements are unmet. Add a bounded launcher preflight and report which runtime the app actually selected.

On Linux, `~/.config/ClusterLens/ClusterLens.conf` stores preferences, folder choices, and scan approvals. The default Data Home, `~/.local/share/ClusterLens/`, stores both durable databases and derived caches. Restore durable local data from backup and rebuild derived data from the original photo folders. If a custom Data Home becomes unavailable, explain the fallback and offer to reconnect.

Every user-visible background operation should have a Jobs entry with a real count or an indeterminate bar and a named phase. Aggregate fast thumbnail work by viewport. Retain exact outcomes after cancellation and switching workspaces.

## Small Machine target

Qualify Linux x86-64 first with two cores and 2 GB RAM. Reserve 512 MiB for the OS and desktop during qualification. The app and workers must complete a fixed 10,000-photo run under a 1.5 GiB cgroup with swap disabled. Measure browsing, indexing, grouping, face scanning, Find, and restart recovery with real pinned assets. Record a blocked or unverified qualification explicitly.
