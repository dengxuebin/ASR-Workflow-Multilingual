# Complete the V2.4.1 GitHub Release Asset

This repository branch contains the release metadata and checksum, but the GitHub connector used to publish it cannot upload binary release assets.

To finish the release using the GitHub web interface:

1. Open https://github.com/dengxuebin/ASR-Workflow-Multilingual/releases
2. Select **Draft a new release**.
3. Create tag `v2_4_1_Progress_Hotfix` targeting branch `release/v2.4.1`.
4. Set the release title to **ASR Workflow Unified V2.4.1 — Progress Display Hotfix**.
5. Attach `ASR_workflow_v2_4_1_Progress_Hotfix.zip` from the build/download location.
6. Optionally attach `ASR_workflow_v2_4_1_Progress_Hotfix.zip.sha256`.
7. Use `RELEASE_NOTES_V2_4_1.md` as the release description and publish.

Before publishing, verify the ZIP SHA-256 equals:

`dd044afd3f7554467ef13e2c01f9e0dd170b73e20386f53ed63a7810302e285b`

The build report states that native Windows CMD rendering and real CrispASR/Intel Arc/Vulkan inference remain to be verified locally.
