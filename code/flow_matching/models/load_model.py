from pathlib import Path
import numpy as np
import torch
from models.models import FlowMatching
from models.save_model import save_model
from training.train import train_model


def load_model(model_path, model_params, data_params, training_params, device):
    '''
    Load a trained flow matching model, or train one if its checkpoint is absent

    Args:
        model_path: path to checkpoint file
        model_params: model architecture settings
        data_params: settings used to generate the training data
        training_params: loss function, data loader, epochs, and learning rate
        device: device used for training and inference

    Returns:
        model: flow matching velocity network
        loss_data: mean loss values during training
    '''
    model_path = Path(model_path)
    #-------------------- Load Model ------------------------------------------------------------------------------------
    if model_path.exists():
        print(f'Loading model from: {model_path}')
        save = torch.load(model_path, map_location=device, weights_only=True)
        if save['model_type'] != 'flow_matching' or save['model_params'] != model_params or save['data_params'] != data_params:
            raise ValueError('Checkpoint model or data settings do not match the current configuration')
        # create model and load trained weights and loss values
        model = FlowMatching(**model_params).to(device)
        model.load_state_dict(save['state_dict'])
        loss_data = np.array(save['loss_data'])
        model.eval()
        print('done.\n')
        return model, loss_data
    #-------------------- Create and Train Model ------------------------------------------------------------------------
    print('Training new flow matching model...')
    model = FlowMatching(**model_params).to(device)
    loss_fcn, training_loader, epochs, learn_rate = training_params
    loss_data = train_model(model, loss_fcn, training_loader, epochs, data_params.get('num_components'), learn_rate)
    # save trained model and return it in evaluation mode
    save_model(model, model_path, model_params, data_params, loss_data)
    model.eval()
    return model, loss_data
