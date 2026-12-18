# Guidelines for Contributing

As a scientific community-driven software project, Bambi welcomes contributions from interested individuals or groups.
These guidelines are provided to give potential contributors information to make their contribution compliant with the conventions of the Bambi project,
and maximize the probability of such contributions to be merged as quickly and efficiently as possible.

There are 4 main ways of contributing to the Bambi project (in descending order of difficulty or scope):

- Adding new or improved functionality to the existing codebase
- Fixing outstanding issues (bugs) with the existing codebase.
They range from low-level software bugs to higher-level design problems
- Contributing or improving the documentation (`docs`) or examples (`bambi/examples`)
- Submitting issues related to bugs or desired enhancements

## AI policy

You are responsible for every change you submit.
If you use an AI agent to assist with a pull request, you must direct the work,
review each change, verify the results, and be able to explain your decisions to reviewers.
We do not accept fully agentic pull requests,
where an agent handles the task from start to finish without meaningful human oversight,
even if you disclose its use.

### Communication

Write issues, PR descriptions, discussion posts, and comments in your own words.
While you may use AI to improve clarity, translate your text, or challenge your reasoning,
you should always be the one engaging with reviewers and answering their questions.

As maintainers, we know how to use AI tools. If we want an agent's opinion, we can ask it directly.
What we need from you is your experience with Bambi and your judgment.
Relaying an agent's replies leaves us to reconstruct what happened and verify its claims.

- In an issue, describe what you tried and how the problem affects your work.
  Verify the details and run any reproduction steps yourself before posting.
- In a PR, explain what problem the change solves for you, what you changed,
  and how you verified it.

### Disclosure

If you use AI, your issue, PR description, or comment must explain which tools you
used and how each one helped, even if you only used them to translate or polish
your writing. Specify which parts of the text, code, tests, or documentation each
tool wrote, even if you later edited them. If you quote AI output in a discussion,
use a block quote and explain its relevance in your own words.

> I used Copilot to draft the regression test and ChatGPT to translate this description.
> I checked the expected value by hand and ran the test before and after the fix.

A human author must take responsibility for each commit.
Do not credit AI tools as authors or co-authors, including in `Co-authored-by` trailers.

### Tests

More tests do not necessarily improve coverage.
Follow the existing [testing guidelines](#pull-request-checklist) and
extend a relevant test with an assertion or a parametrized case when possible.
Add a separate test when it covers distinct behavior.
For a bug fix, verify that the test fails before the fix and passes afterward.
Derive expected results independently of the implementation under test.

### New contributors

If you're new to contributing to Bambi,
**each PR must address a concrete need you encountered while using Bambi**,
whether or not you used AI.
This includes issues labeled `good first issue` or `help wanted`.
A small experiment or personal project is enough.
An interest in learning Bambi or qualifying for a grant alone is insufficient.

Describe the task, where you ran into the problem, and how your change helps.
For example, if you're improving the prediction documentation,
explain which part of your analysis prompted the change.

> I fitted a model with a random intercept for each school. When predicting for a
> new school, I couldn't tell how Bambi would handle its random intercept.
> This example shows how to make that prediction and interpret the uncertainty.

Be prepared to discuss your example with reviewers.

If you're building a public record of open source work, consider what that record says about you.
Sending AI agents to open pull requests across multiple projects may not be as impressive as you think. It could lead future collaborators and employers to question your technical judgment and your respect for maintainers’ time.
A single well-chosen fix that you can explain and
see through review can do more for your reputation than dozens of automated PRs.

### Enforcement

When contributors violate this policy, maintainers may close or ignore their issues
and pull requests without reviewing them or explaining why. We may also hide comments
or ban contributors from participating in the project.

This policy is inspired by [ArviZ](https://python.arviz.org/en/latest/contributing/ai_policy.html)
and [PyTensor](https://github.com/pymc-devs/pytensor/blob/main/AI_POLICY.md).

## Opening issues

We appreciate being notified of problems with the existing Bambi code.
We prefer that issues be filed the on [Github Issue Tracker](https://github.com/bambinos/bambi/issues),
rather than on social media or by direct email to the developers.

Please verify that your issue is not being currently addressed by other issues or pull requests by using the GitHub search tool to look for key words in the project issue tracker.

## Contributing code via pull requests

While issue reporting is valuable, we strongly encourage users who are inclined to do so to submit patches for new or existing issues via pull requests.
This is particularly the case for simple fixes, such as typos or tweaks to documentation, which do not require a heavy investment of time and attention.

Contributors are also encouraged to contribute new code to enhance Bambi's functionality, also via pull requests.

The preferred workflow for contributing to Bambi is to fork
the [GitHub repository](https://github.com/bambinos/bambi/), clone it to your local machine,
and develop on a feature branch.

For more instructions see the [Pull request checklist](#pull-request-checklist)

### Code Formatting

For code generally follow the
[TensorFlow's style guide](https://www.tensorflow.org/versions/master/how_tos/style_guide.html)
or the [Google style guide](https://github.com/google/styleguide/blob/gh-pages/pyguide.md)
Both more or less follows PEP 8.

### Docstring formatting

Docstrings should follow the
[NumPy docstring guide](https://numpydoc.readthedocs.io/en/latest/format.html)
Please reasonably document any additions or changes to the codebase, when in doubt, add a docstring.

## Steps

1. Fork the [project repository](https://github.com/bambinos/bambi/) by clicking on the
'Fork' button near the top right of the main repository page.
This creates a copy of the code under your GitHub user account.

1. Clone your fork of the Bambi repo from your GitHub account to your local disk, and add the base repository as a remote:

   ```bash
   git clone git@github.com:<your GitHub handle>/bambi.git
   cd bambi
   git remote add upstream git@github.com:bambinos/bambi.git
   ```

1. Create a feature branch (e.g. `my-feature`) to hold your development changes:

   ```bash
   git checkout -b <your branch name>
   ```

   **Always use a feature branch**.
   It's good practice to never routinely work on the `main` branch of any repository.

1. Set up a [Pixi](https://pixi.sh/latest/) development environment (**only the first time**).

   1. If you don't have Pixi installed, please follow the [official installation instructions](https://pixi.sh/latest/installation/).

   1. This project defines multiple environments. For development, we need `dev`, which contains
   all the dependencies groups that are useful for development. To install it: 

      ```bash
      pixi install -e dev
      ```

   1. Set up `pre-commit`:

      ```bash
      pixi run -e dev pre-commit-setup
      ```

1. Activate the `dev` environment:

   ```bash
   pixi shell -e dev
   ```

   And use `exit` to deactivate it, when needed.

1. Develop the feature on your feature branch. Add changed files using `git add` and then `git commit` files:

   ```bash
   git add <modified files>
   git commit -m "Message summarizing commit changes"
   ```

   to record your changes locally.
   After committing, it is a good idea to sync with the base repository in case there have been any changes:

   ```bash
   git fetch upstream
   git rebase upstream/main
   ```

   Then, push the changes to your branch on your fork on GitHub with:

   ```bash
   git push -u origin <your branch name>
   ```

6. Go to the GitHub web page of your fork of the Bambi repo.
   Click the **'Pull Request'** button to send your changes to the project's maintainers for review.
   This will send an email to the committers.

## Building the documentation locally

The documentation is built using [Great Docs](https://posit-dev.github.io/great-docs/)
and [Quarto](https://quarto.org/). The `dev` Pixi environment includes the Python
dependencies. Install Quarto 1.9.18 or later separately using the
[official installation instructions](https://quarto.org/docs/get-started/).

Run these commands from the repository root:

```bash
pixi run -e dev great-docs build
pixi run -e dev great-docs preview
```

Configuration lives in `docs/great-docs.yml`. Edit API docstrings in the Python source,
narrative pages in `docs/`, and examples in `docs/notebooks/`. The build
copies the Jupyter notebooks into the generated project and renders their saved outputs.
To update a notebook's results, execute and save it before building the site.

For live preview while editing pages or docstrings, use:

```bash
pixi run -e dev great-docs build --watch
```

Great Docs generates the Quarto project in `docs/_quarto/default/` and publishes the
site to `docs/_site/`. Both directories are disposable build output. Customize the
site through `docs/great-docs.yml` rather than editing the generated `_quarto.yml`.
If migrating an existing checkout, move or remove the old `docs/_site/` directory
before the first build: Great Docs refuses to replace output it did not generate.

## Pull request checklist

Read and follow the [AI policy](#ai-policy), including the
[requirements for new contributors](#new-contributors).

We recommend that your contribution complies with the following guidelines before you submit a pull request:

- If your pull request addresses an issue, please use the pull request title to describe the issue
and mention the issue number in the pull request description.
This will make sure a link back to the original issue is created.

- Please use a Draft Pull Request to indicate an incomplete contribution or work in progress.
Draft PRs may be useful to (1) signal you are working on something and avoid duplicated work,
(2) request early feedback on functionality or API, or (3) seek collaborators.

- Run any of the pre-existing examples notebooks that contain analyses that would be affected by
your changes to ensure that nothing breaks. This is a useful opportunity to not only check your
work for bugs that might not be revealed by unit test, but also to show how your contribution 
improves ArviZ for end users.

- All public functions and methods must have informative NumPy-style docstrings,
including Examples and, when appropriate, See Also, References, and Notes.

- New functionality must be covered by tests, and tests context must follow the
[pytest fixture pattern](https://docs.pytest.org/en/latest/fixture.html#fixture).

- When adding additional functionality, provide at least one example script or Jupyter Notebook in the `bambi/examples/` folder.
Have a look at other examples for reference. Examples should demonstrate why the new functionality is useful in practice and,
if possible, compare it to other methods available in Bambi.

- Your code follows the style guidelines of the project:

  ```shell
  pixi run -e dev pre-commit run --all
  ```

- Your code passes pylint

  ```shell
  pixi run -e dev pylint bambi
  ```

* All **tests must pass**.

  ```shell
  pixi run -e dev python -m pytest tests
  ```

**This guide was derived from the [ArviZ guide to contributing](https://github.com/arviz-devs/arviz/blob/main/CONTRIBUTING.md)**
