# Physics informed neural networks

This is the code for our solution to the final project in [02456 Deep Learning](https://kurser.dtu.dk/course/02456).

> [!NOTE]
> No LLMs and any AI tools were used for any code, writing, or research of this assignment.

## Repository overview

We used [uv](https://docs.astral.sh/uv/) for managing this project, and it is therefore a requirement to run any of the code.

[`src/dl_02456/`](src/dl_02456/) contains the main part of the code. Additional experiments were done in [`notebooks/`](notebooks/).

Most of the modules used for task 2 are available in the [`oscillator/`](src/dl_02456/oscillator/) subdirectory, and most of the modules for task 3 are available in the [`kinetics/`](src/dl_02456/kinetics/) subdirectory.

To make our own lifes easier, and to make it easier for us to compare different models, we used [MLflow](https://mlflow.org/) for tracking experiments.
In combination with this, we crated YAML config files ([`configs/`](configs/)) for each experiment to keep track of all (hyper)parameters.

### Commands cheat sheet

To start a training run:

```
uv run train-model --config [config] [ optional: --figure-dir [figure-dir] ]
```

To train **all** models within an experiment:

```
uv run train-experiment --experiment [experiment_name] [ optional: --show-plots ]
```

To launch MLflow, loading the correct database file:

```
uv run launch-mlflow
```

(Remember <kbd>Ctrl</kbd>+<kbd>C</kbd> to quit)

To launch [marimo](https://marimo.io/) (for some of the notebooks):

```
uv run marimo edit notebooks/
```

(Remember <kbd>Ctrl</kbd>+<kbd>C</kbd> to quit)

![meme](https://blogger.googleusercontent.com/img/b/R29vZ2xl/AVvXsEhgAfET7S5liNr_Bvd9W2TN0sVx9YelDhVB4LY7CAgKbdMVd8anFdxQKNunekUPZC4fiS9mqdn0kUByuKhy28nKUcNCjl51HEGcpOTeTf9009yUX8x9XgxBCOt8EV7IGQ5N5R6aUPGAxy8/s1600/IMG_2294.JPG)
