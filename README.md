## INTRO
This github repo is the implementation of GPT2 model from scratch following Sebastian Raschka's book [Build a Large Language Model (From Scratch)](https://amzn.to/4fqvn0D). For more information and deep dive into the actual code follow his official [github](https://github.com/rasbt/LLMs-from-scratch).

## FILE STRUCTURE
```
|- config               # Includes GPT2 Configuration dictionary
|- data                 # Includes Dataloader generator
|----- data.py
|- models               # Includes GPT2 model definition
|----- attention.py
|----- GPTmodel.py
|----- linear.py
|----- transformer.py
|----- utils.py
|- training             # Includes model training and evaluation code
|----- train.py
|----- valid.py
|- utils                # Includes necessary util codes
|----- loss.py
|----- plotter.py
|----- utils.py
|main.py                # Main code
|download_data.py       # Code to download the text data
```
## Initial Run
First you need to download the text file data called "the-verdict.txt". Run following code to do so
```
python download_data.py
```

## Main Run
To run the code which includes training the model on the data, run `main.py`
```
python main.py
```