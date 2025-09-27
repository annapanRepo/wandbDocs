---
menu:
  tutorials:
    identifier: pytorch
    parent: integration-tutorials
title: PyTorch
weight: 1
---


Use [W&B](https://wandb.ai) for machine learning experiment tracking, dataset versioning, and project collaboration.

{{< img src="/images/tutorials/huggingface-why.png" alt="Benefits of using W&B" >}}

## What this notebook covers

In this tutorial, you learn how to integrate W&B with your PyTorch code to add experiment tracking to your pipeline.
This tutorial uses Google Colab. For general information about this service, see [Google Colaboratory ](https://colab.google/).
{{< cta-button colabLink="https://colab.research.google.com/github/wandb/examples/blob/master/colabs/pytorch/Simple_PyTorch_Integration.ipynb" >}}
You can also follow along with a [video tutorial](https://wandb.me/pytorch-video). 

To add W&B experiment tracking to your pipeline, you'll go through these steps:
1. General setup
2. Install W&B
3. Import W&B and log in
4. Track metadata and hyperparameters with `wandb.init`
5. Define data loading and the model
6. Log gradients and metrics with `run.watch` and `run.log`
7. Optional: Save the model with `run.save`
8. Run training and explore metrics in W&B


## Step 1: General setup

To set up your Jupyter notebook for this tutorial, include the following code
 to make your results reproducible.  This sets random seeds other behaviors to
 get deterministic behavior out of the GPU.

```python
import os
import random

import numpy as np
import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as transforms
from tqdm.auto import tqdm

# Ensure deterministic behavior.
torch.backends.cudnn.deterministic = True
random.seed(hash("setting random seeds") % 2**32 - 1)
np.random.seed(hash("improves reproducibility") % 2**32 - 1)
torch.manual_seed(hash("by removing stochasticity") % 2**32 - 1)
torch.cuda.manual_seed_all(hash("so runs are repeatable") % 2**32 - 1)

# Device configuration.
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# Remove slow mirror from list of MNIST mirrors.
torchvision.datasets.MNIST.mirrors = [mirror for mirror in torchvision.datasets.MNIST.mirrors
                                      if not mirror.startswith("http://yann.lecun.com")]
```

## Step 2: Install W&B

Install the `wandb` library using `pip`.

```python
!pip install wandb onnx -Uq
```

The `!` character at the beginning of the command tells a Jupyter notebook to
 run the command in a shell.

## Step 3: Import W&B and log in

To log data to W&B's web service, you need to log in to your account.

If this is your first time using W&B, sign up for a free account at the link 
that appears.


```
import wandb

wandb.login()
```



## Step 4: Track metadata and hyperparameters with `wandb.init`

The training pipeline begins by defining the experiment. Specify the 
hyperparameters you want to use and any metadata that describes the run.

A common approach is to store this information in a `config` dictionary (or a 
similar object) so that you can access it consistently during training.

In this example, only a few hyperparameters vary, while the rest are fixed. 
Any parameter in your model can be included in the `config`.

The example also includes metadata, such as the dataset (MNIST) and the model
 type (a convolutional neural network (CNN)). Adding this context makes it 
 easier to compare runs later. For instance, you could distinguish runs that 
 use fully connected architectures on CIFAR from runs that use CNNs on MNIST.


```python
config = dict(
    epochs=5, 
    classes=10,
    kernels=[16, 32],
    batch_size=128,
    learning_rate=0.005,
    dataset="MNIST",
    architecture="CNN")
```

The following code defines a typical model-training pipeline with three phases:

1. Create the model, associated data, and optimizer using `make`.
2. Train the model using `train`.
3. Test the model using `test` to evaluate performance.

```python
def model_pipeline(hyperparameters):

    # Initialize W&B around your pipeline, passing in your configuration dictionary of hyperparameters. 
    with wandb.init(project="pytorch-demo", config=hyperparameters) as run:
        # Access all hyperparameters through run.config to keep logging consistent.
        config = run.config

        # Create the model, data, and optimizer.
        model, train_loader, test_loader, criterion, optimizer = make(config)
        print(model)

        # Train the model.
        train(model, train_loader, criterion, optimizer, config)

        # Test the model.
        test(model, test_loader)

    return model
```

This pipeline looks like a standard training loop, with one key difference: it
 runs inside the context of `wandb.init`.
- Calling `wandb.init` wraps the pipeline and connects your code to W&B servers.
- Passing the `config` dictionary logs all hyperparameters for the run.
- Using `run.config` ensures that the values you log are the values used during 
training.


**Note:** W&B runs code in separate processes so that issues on our end don't 
stop your code from running.
Once the issue is resolved, you can log the data with `wandb sync`.

The following code defines `make` and uses the `config` object to get the 
hyperparameters.
```python
def make(config):
    # Data preparation.
    train, test = get_data(train=True), get_data(train=False)
    train_loader = make_loader(train, batch_size=config.batch_size)
    test_loader = make_loader(test, batch_size=config.batch_size)

    # Model initialization.
    model = ConvNet(config.kernels, config.classes).to(device)

    # Loss function and optimizer setup.
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.learning_rate)
    
    return model, train_loader, test_loader, criterion, optimizer
```

## Step 5: Define data loading and the model

Define how to load the dataset and how the model is structured. This logic is
 independent of W&B.

Load a subset of MNIST and build a data loader:

```python
# Return a subset of MNIST dataset by sampling every n-th element (where n is slice).
def get_data(slice=5, train=True):
    full_dataset = torchvision.datasets.MNIST(root=".",
                                              train=train, 
                                              transform=transforms.ToTensor(),
                                              download=True)
    # Take next slice (equivalent to slicing with [::slice]) 
    sub_dataset = torch.utils.data.Subset(
      full_dataset, indices=range(0, len(full_dataset), slice))
    
    return sub_dataset

# Return a DataLoader for the given dataset.
def make_loader(dataset, batch_size):
    loader = torch.utils.data.DataLoader(dataset=dataset,
                                         batch_size=batch_size, 
                                         shuffle=True,
                                         pin_memory=True, num_workers=2)
    return loader
```

Define a convolutional neural network for MNIST:


```python
# Conventional and convolutional neural network

class ConvNet(nn.Module):
    def __init__(self, kernels, classes=10):
        super(ConvNet, self).__init__()
        
        self.layer1 = nn.Sequential(
            nn.Conv2d(1, kernels[0], kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.layer2 = nn.Sequential(
            nn.Conv2d(16, kernels[1], kernel_size=5, stride=1, padding=2),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2))
        self.fc = nn.Linear(7 * 7 * kernels[-1], classes)
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        return out
```

## Step 6: Log gradients and metrics with `run.watch` and `run.log`

Use `run.watch` to track gradients and model parameters during training. Call
 it before starting the training loop. After that, training continues as 
 usual: iterate over epochs and batches, run forward and backward passes, and
 apply the optimizer.

Use `run.log` to record training metrics. Instead of printing values to the 
terminal, pass them as key–value pairs in a dictionary. Optionally, include 
the `step` to indicate the current training step.  

```python
def train(model, loader, criterion, optimizer, config):
    # Initialize W&B for this training run. 
    run = wandb.init(project="pytorch-demo", config=config)
	# Track gradients and parameters.
    run.watch(model, criterion, log="all", log_freq=10)

    # Run training and track with wandb.
    total_batches = len(loader) * config.epochs
    example_ct = 0  # Number of examples seen.
    batch_ct = 0
    for epoch in tqdm(range(config.epochs)):
        for _, (images, labels) in enumerate(loader):

            loss = train_batch(images, labels, model, optimizer, criterion)
            example_ct +=  len(images)
            batch_ct += 1

            # Report metrics every 25th batch.
            if ((batch_ct + 1) % 25) == 0:
                train_log(loss, example_ct, epoch)


def train_batch(images, labels, model, optimizer, criterion):
    images, labels = images.to(device), labels.to(device)
    
    # Forward pass.
    outputs = model(images)
    loss = criterion(outputs, labels)
    
    # Backward pass.
    optimizer.zero_grad()
    loss.backward()

    # Step with optimizer.
    optimizer.step()

    return loss
	
	
def train_log(loss, example_ct, epoch):
    with wandb.init(project="pytorch-demo") as run:
        # Log the dictionary of metrics to record for this step.
        run.log({"epoch": epoch, "loss": loss}, step=example_ct)
        print(f"Loss after {str(example_ct).zfill(5)} examples: {loss:.3f}")
```
**Note:** In `run.log`, using the number of examples processed (`example_ct`)
 often makes it easier to compare across batch sizes, but you can use raw 
 steps or batch count. For long runs, you can also log by `epoch`.  

## Step 7: Optional: Save model with `run.save`

You can optionally save the model's architecture and parameters to W&B.  For 
example, this keeps track of which `.h5` or `.pb` values correspond to which 
training run.


The following code exports the model in the [Open Neural Network eXchange 
(ONNX) format](https://onnx.ai/) for maximum compatibility, then saves it 
with `run.save`. 

```python
def test(model, test_loader):
    model.eval()

    with wandb.init(project="pytorch-demo") as run:
        # Run the model on some test examples.
        with torch.no_grad():
            correct, total = 0, 0
            for images, labels in test_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

            print(f"Accuracy of the model on the {total} " +
                f"test images: {correct / total:%}")
            
            run.log({"test_accuracy": correct / total})

        # Save the model in the exchangeable ONNX format.
        torch.onnx.export(model, images, "model.onnx")
        run.save("model.onnx")
```

For more advanced `wandb` features for storing, versioning, and distributing
models, check out our [Artifacts tools](https://www.wandb.com/artifacts).

## Step 8: Run training and explore metrics in W&B

With the pipeline defined, you can now run a fully tracked experiment. 

```python
# Build, train and analyze the model with the pipeline.
model = model_pipeline(config)
```
When the `with wandb.init` block exits, W&B prints a summary of the results in
 the notebook cell output. This includes W&B links to the documentation, the 
 project page (which organizes runs), and the run page (which stores results).  

Click the link to open the run page, and explore these tabs on the dashboard:  

- **Charts**: Track gradients, parameter values, and loss during training.  
- **System**: View system metrics such as disk I/O, CPU usage, and GPU 
utilization.  
- **Logs**: Review console output captured during training.  
- **Files**: Access artifacts such as `model.onnx`. Once training is complete,
 you can open the model with the 
 [Netron viewer](https://github.com/lutzroeder/netron).  

The following image shows an example W&B dashboard for a training run:
{{< img src="/images/tutorials/pytorch.png" alt="W&B dashboard showing results for training run." >}}

This completes the tutorial to integrate W&B with your PyTorch code to add 
experiment tracking to your pipeline. 

## Test Hyperparameters with Sweeps

This tutorial only used a single set of hyperparameters. However, an important
 part of most ML workflows is iterating over a number of hyperparameters.  You
 can use W&B Sweeps to automate hyperparameter testing and explore the space 
 of possible models and optimization strategies.

To run a hyperparameter sweep with W&B, do the following:

1. Define the sweep. Create a 
[sweep configuration]({{< relref "/guides/models/sweeps/define-sweep-configuration" >}}).  
Your sweep configuration defines qualities of your sweep search such as the 
parameters to search, the search strategy, and the optimization metric.

2. Initialize the sweep. 
`sweep_id = wandb.sweep(sweep_config)`

3. Run the sweep agent. 
`wandb.agent(sweep_id, function=train)`

For a tutorial on running a hyperparameter sweep with W&B, see 
[Organizing hyperparameter sweeps in PyTorch with W&B](https://wandb.me/sweeps-colab).

{{< img src="/images/tutorials/pytorch-2.png" alt="PyTorch training dashboard showing sweeps" >}}


## Example Gallery

Explore examples of projects tracked and visualized with W&B in our 
[Gallery](https://app.wandb.ai/gallery).

## Advanced Setup
W&B also provides options for specialized training environments and workflows:  
- [Environment variables]({{< relref "/guides/hosting/env-vars/" >}}): Set API 
keys in environment variables so you can run training on a managed cluster.
- [Offline mode]({{< relref "/support/kb-articles/run_wandb_offline.md" >}}): Use
 `dryrun` mode to train offline and sync results later.
- [On-prem]({{< relref "/guides/hosting/hosting-options/self-managed" >}}): 
Install W&B in a private cloud or air-gapped servers in your own infrastructure.
 We have local installations for everyone from academics to enterprise teams.
- [Sweeps]({{< relref "/guides/models/sweeps/" >}}): Set up hyperparameter 
search quickly with the lightweight tuning tool.
