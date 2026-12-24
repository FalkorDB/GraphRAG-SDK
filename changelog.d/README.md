# Changelog fragments

Don't edit `CHANGELOG.md` in a pull request. Add a fragment file here instead;
the release process collects the fragments into `CHANGELOG.md`. Separate files
mean pull requests no longer conflict on the `## [Unreleased]` section.

## Adding a fragment

Name the file `<PR number>.<type>.md`, for example `541.fixed.md`. The type is
the [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) section the entry
belongs to:

| Type | Section |
|---|---|
| `added` | `### Added` |
| `changed` | `### Changed` |
| `deprecated` | `### Deprecated` |
| `removed` | `### Removed` |
| `fixed` | `### Fixed` |
| `security` | `### Security` |

Write the entry Markdown exactly as it should appear in `CHANGELOG.md`, without
the leading `- ` bullet. Include the PR or issue link yourself; nothing is
appended. Continuation lines need no indentation; the build indents them under
the bullet (a fragment whose continuation lines are already indented by two
spaces is left as is):

```markdown
**Extraction treats `null` text fields as absent**
([#523](https://github.com/FalkorDB/GraphRAG-SDK/pull/523)) rather than
turning them into the string `"None"`.
```

For a second entry of the same type in one PR, add a counter:
`541.fixed.1.md`. For an entry with no PR number, prefix the name with `+`,
for example `+gliner-pin.fixed.md`.

Preview the result from `graphrag_sdk/`:

```bash
towncrier build --draft --version X.Y.Z
```

## Releasing

From `graphrag_sdk/`, with the dev dependencies installed
(`pip install -e ".[dev]"`):

```bash
towncrier build --version X.Y.Z
```

This inserts a `## [X.Y.Z]` section with `### Added`, `### Fixed`, and other
subsections right below `## [Unreleased]` in `CHANGELOG.md`, and deletes
(`git rm`) the fragments it used. Add the release summary paragraph by hand
below the new heading if the release needs one, then commit.

`## [Unreleased]` stays in `CHANGELOG.md` as the point where towncrier inserts
each release; keep it. `README.md` and `template.md` in this directory are not
fragments and are left in place.
