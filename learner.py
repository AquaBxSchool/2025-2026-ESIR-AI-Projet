from tqdm.notebook import tqdm
import torch
import numpy as np
import matplotlib.pyplot as plt
import time

from ignite.engine import (
    Engine,
    Events,
    create_supervised_trainer,
    create_supervised_evaluator,
)
from ignite.metrics import Accuracy, Loss, GpuInfo
from ignite.handlers import EarlyStopping,ProgressBar

def learn(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    criterion: torch.nn.Module,
    train_data: torch.utils.data.DataLoader,
    test_data: torch.utils.data.DataLoader,
    valid_data: torch.utils.data.DataLoader,
    device,
    max_epochs: int,
    scheduler_patience = 10,
    early_stop_patience = 10,
    title:str = ""
):
    start_time = time.time()

    model = torch.compile(model).to(device)
    criterion = criterion.to(device)



    def train_step(engine, batch):
        model.train()
        optimizer.zero_grad()
        y1 = batch["input_ids"].to(device)
        y2 = model(y1)
        loss = criterion(y1, y2)
        loss.backward()
        optimizer.step()
        return loss.item()

    trainer = Engine(train_step)

    def validation_step(engine, batch):
        model.eval()
        with torch.no_grad():
            y = batch["input_ids"].to(device)
            y_pred = model(y)
            return y_pred, y

    train_evaluator = Engine(validation_step)
    test_evaluator  = Engine(validation_step)
    valid_evaluator = Engine(validation_step)



    val_metrics = {"accuracy": Accuracy(), "loss": Loss(criterion)}

    # trainer = create_supervised_trainer(model, optimizer, criterion, device)
    # train_evaluator = create_supervised_evaluator(
    #     model, metrics=val_metrics, device=device
    # )
    # test_evaluator = create_supervised_evaluator(
    #     model, metrics=val_metrics, device=device
    # )
    # valid_evaluator = create_supervised_evaluator(
    #     model, metrics=val_metrics, device=device
    # )


    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, patience=scheduler_patience
    )

    def score_function(engine : Engine):
        return - engine.state.metrics['loss']

    handler = EarlyStopping(patience=early_stop_patience, score_function=score_function, trainer=trainer)
    test_evaluator.add_event_handler(Events.EPOCH_COMPLETED, handler)

    iterator = tqdm(desc=title)

    # GpuInfo().attach(trainer, name='gpu')
    ProgressBar(persist=False).attach(
        trainer, #metric_names=["gpu:0 mem(%)", "gpu:0 util(%)"]
    )

    train_losses = []
    test_losses = []
    train_accs = []
    test_accs = []

    @trainer.on(Events.EPOCH_COMPLETED)
    def log_results(trainer:Engine):
        train_evaluator.run(train_data)
        test_evaluator.run(test_data)

        train_loss = train_evaluator.state.metrics["loss"]
        test_loss = test_evaluator.state.metrics["loss"]
        train_acc = train_evaluator.state.metrics["accuracy"]
        test_acc = test_evaluator.state.metrics["accuracy"]

        scheduler.step(test_loss)


        train_losses.append(train_loss)
        test_losses.append(test_loss)
        train_accs.append(train_acc)
        test_accs.append(test_acc)
        iterator.update(1)
        iterator.set_postfix(
            {
                "lr": f"{scheduler.get_last_lr()[0]:.8f}",
                "train_losses": f"{train_loss:.8f}",
                "test_losses": f"{test_loss:.8f}",
                "train_acc": f"{train_acc:.8f}",
                "test_acc": f"{test_acc:.8f}",
            }
        )

    trainer.run(train_data, max_epochs=max_epochs)
    valid_evaluator.run(valid_data)

    end_time = time.time()
    elapsed_time = end_time - start_time


    return train_losses, test_losses, train_accs, test_accs, elapsed_time, valid_evaluator.state.metrics["accuracy"]


def plot_results(train_losses, test_losses, train_acc, test_acc, elapsed_time, accuracy_valid, title="Results"):
    fig, axs = plt.subplots(1, 2, figsize=(12, 5))

    fig.suptitle(f"{title}\nTraining Time: {elapsed_time}s\nAccuracy Valid: {accuracy_valid}")

    axs[0].plot(train_losses, label="Train Loss")
    axs[0].plot(test_losses, label="Test Loss")
    axs[0].set_title("Loss")
    axs[0].set_xlabel("Epochs")
    axs[0].set_ylabel("Loss")
    axs[0].legend()

    axs[1].plot(train_acc, label="Train Accuracy")
    axs[1].plot(test_acc, label="Test Accuracy")
    axs[1].set_title("Accuracy")
    axs[1].set_xlabel("Epochs")
    axs[1].set_ylabel("Accuracy")
    axs[1].legend()

    idx_max = int(np.argmax(train_acc))
    val_max = train_acc[idx_max]

    plt.scatter(idx_max, val_max)
    plt.annotate(((idx_max, val_max)), xy=(idx_max, val_max))

    idx_max = int(np.argmax(test_acc))
    val_max = test_acc[idx_max]

    plt.scatter(idx_max, val_max)
    plt.annotate(((idx_max, val_max)), xy=(idx_max, val_max))

    plt.tight_layout()
    plt.show()
