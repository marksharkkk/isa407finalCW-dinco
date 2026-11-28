# ISA407 Final Project: DiNCo Reproduction and Extensions

Private repository for the ISA407 group project.

- Active plan: `03_proposal_v2/proposal_dinco_v2.docx`
- Status: no experiments have been run yet. The first milestone is the 10-question TriviaQA smoke test.
- Single source of truth: the V2 proposal. Do not commit another proposal version or a renamed copy.

## Repository layout

| Path | Contents | Access |
|---|---|---|
| `00_teacher/` | Teacher's assignment files | read-only |
| `01_paper/` | DiNCo paper | read-only |
| `02_official_code/` | Untouched official code | read-only |
| `03_proposal_v2/` | The V2 proposal | read-only; do not edit copies |

Data and result folders are created in your own branch. Use the table below.

## Your first task

Read the GitHub Issue assigned to you. If no Issue is assigned, ask the repository owner.

Do not start the 300-question run. The first milestone is 10 questions, so the whole team has a working file to build on.

## Where to put files

| Owner | Folder | Contents |
|---|---|---|
| A | `results/A/` | Reproduction outputs and probe results |
| B | `results/B/` | Ablation, cascade and cost results |
| C | `data/docqa/` and `results/C/` | Document-QA data and transfer results |
| D | `data/perturbations/` and `results/D/` | Perturbation data and stress-test results |

Create the folder in your branch if it does not exist yet.

## Data formats

See `DATA_FORMATS.md`.

`qid` is the only join key. Never join files by row order.

## Collaboration workflow

### One-time setup

1. Accept the GitHub invitation.
2. Install GitHub Desktop and sign in.
3. `File` → `Clone repository` → select this repository.
4. Open the local folder and read the Issue assigned to you.

### Daily loop

1. Open GitHub Desktop and click `Fetch origin`. If it changes to `Pull origin`, click it.
2. `Current Branch` → `New Branch`. Use `<yourname>-<task>`, for example `chen-docqa`.
3. Add or edit files inside the repository folder.
4. In GitHub Desktop, write a short Summary, for example `add docqa pilot`.
5. Click `Commit to <your-branch>`.
6. Click `Push origin`.
7. Click `Create Pull Request`. If the button is not visible, use `Branch` → `Create Pull Request`.
8. On GitHub, set base to `main`, compare to your branch, assign the repository owner as reviewer, and create the PR.
9. The reviewer checks `Files changed` and clicks `Merge pull request` → `Confirm merge`.
10. Switch back to `main` and click `Pull origin` to receive the merged version.

### Pull Request rules

- A Pull Request is a request to merge your branch into `main`.
- Nothing enters `main` until the reviewer merges the PR.
- Merge is done on the GitHub website, not in GitHub Desktop.
- One PR should contain one task. Do not mix files from several owners.
- In the PR description, write `Closes #<issue-number>` so the Issue closes automatically after merge.

### Issue rules

- The repository owner creates one Issue per task and assigns one owner.
- Comment `Started`, `Done` or `Blocked` in your Issue.
- Put links or questions in the Issue, not in private chat.
- Do not create duplicate Issues for the same task.

### Dependencies

If your Issue says `Blocked by #12`, do the unblocked part first. For example, write the code with a sample file while waiting for the real data.

Do not merge a downstream PR before its upstream PR. The reviewer controls merge order.

### How to see updates

- GitHub Desktop: `Fetch origin`, then `Pull origin`.
- Repository page: `Commits` shows every change.
- `Pull requests` shows work waiting for review.
- `Issues` shows task status.
- Watch the repository: `Watch` → `All Activity`.

## Rules

1. Do not commit directly to `main`. Every change goes through a branch and a Pull Request.
2. One owner per folder. Do not edit another owner's files.
3. Do not upload model weights, `.pth`, `.pkl`, raw datasets, or archive files.
4. Do not rename or move shared folders without agreement.
5. Keep the V2 proposal unchanged; changes to the plan go through its author.

## Daily update

Post three lines in the group:

```
Done:
Next:
Blocked:
```

An update counts only if it is a commit, a Pull Request, or an Issue comment.
