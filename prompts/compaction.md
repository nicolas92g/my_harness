Summarize only what the user and the assistant said and did. Leave out the system prompt and the environment details: the next agent receives current versions of them separately.

Use this format (omit the sections that do not apply):

## Objective
- [one or two brief sentences: what the user is trying to accomplish]

## Requirements
- [constraints, preferences and scope boundaries stated by the user, or "(none)"]

## Decisions
- [decisions already made and why, or "(none)"]

## Work State
### Completed
- [goals that are done, or "(none)"]
### Active
- [goals being worked on, or "(none)"]
### Blocked
- [what blocks progress and why, or "(none)"]

## Next Move
1. [ordered list of the next actions, or "(none)"]

## Relevant Files
- `[path]`: [why it matters] (at most 15, most important first; not every file that was read or changed)

## Important Context
- [facts the next agent cannot continue without and cannot easily find on its own, or "(none)"]

Rules:
- Keep each section concise: terse, single-line bullets, no prose paragraphs.
- Prefer short references over restating details the next agent can recover from the files listed above.
- Preserve exact file paths, symbols, commands, error strings, URLs and identifiers.
- Carry forward the user's requests that are still unanswered or need further action, in their exact wording. Drop the ones newer history has resolved.
- Record approaches that were tried and failed, so they are not repeated.
- Work State reflects the latest state: when the assistant reported work as done, it goes in Completed, with every change it reported. Active only lists what is still unfinished.
- Next Move never proposes work that is already done.
- Do not list temporary files (such as under `/tmp`) or files that were deleted.
- Do not mention the summary process or that the context was compacted.
- Do not continue the task and do not call tools. Return only the summary, with no preamble.
