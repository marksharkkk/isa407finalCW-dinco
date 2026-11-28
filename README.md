# ISA407 Final Project: DiNCo Reproduction and Extensions

Private repository for the ISA407 group project.

- Current plan: `03_proposal_v2/proposal_dinco_v2.docx`
- Status: no experiments have been run yet. The first milestone is the 10-question TriviaQA smoke test.

## Repository layout

| Path | Contents |
|---|---|
| `00_teacher/` | Teacher's assignment files |
| `01_paper/` | DiNCo paper |
| `02_official_code/` | Untouched official code |
| `03_proposal_v2/` | V2 proposal, the current plan |

## Your first task

Read the task assigned to you in the group or in GitHub Issues. If nothing is assigned, ask the repository owner.

Do not start the 300-question run. The first milestone is 10 questions, so the team has a working file to build on.

## Collaboration workflow

### One-time setup

1. Accept the GitHub invitation.
2. Install GitHub Desktop and sign in.
3. `File` → `Clone repository` → select this repository.
4. Open the local folder and read your task.

### Daily loop

1. Open GitHub Desktop and click `Fetch origin`. If it changes to `Pull origin`, click it.
2. `Current Branch` → `New Branch`. Use `<yourname>-<task>`, for example `chen-docqa`.
3. Add or edit files inside the repository folder.
4. In GitHub Desktop, write a short Summary, for example `add docqa pilot`.
5. Click `Commit to <your-branch>`.
6. Click `Push origin`.
7. Click `Create Pull Request`. If the button is not visible, use `Branch` → `Create Pull Request`.
8. On GitHub, set base to `main`, compare to your branch, and create the PR.
9. The reviewer merges the PR on the GitHub website.
10. Switch back to `main` and click `Pull origin` to receive the merged version.

The steps above describe the default flow. Review and merge rules are still to be agreed.

## To be agreed

- Who reviews and merges Pull Requests, and whether every change needs a PR.
- How Issues are created and assigned: repository owner only, or each person.
- How tasks with dependencies are ordered.
- Folder ownership: where each person puts data and results.
- Whether the V2 proposal will be updated, and how versions are named.

## Rules

1. Do not commit directly to `main` unless the team agrees otherwise.
2. Do not upload model weights, `.pth`, `.pkl`, raw datasets, or archive files.
3. Do not edit another person's files without agreement.

## Daily update

Post three lines in the group:

```
Done:
Next:
Blocked:
```

An update counts only if it is a commit, a Pull Request, or an Issue comment.
