import torch


def save_model(model, model_path, model_params, data_params, loss_data):
    '''
    Save flow matching model parameters, weights, and training loss

    Args:
        model: PyTorch velocity network
        model_path: path to checkpoint file
        model_params: model architecture settings
        data_params: settings used to generate the training data
        loss_data: mean loss values during training
    '''
    # save model settings, state, and loss history
    torch.save({
        'model_type': 'flow_matching',
        'model_params': model_params,
        'data_params': data_params,
        'state_dict': model.state_dict(),
        'loss_data': loss_data.tolist()
    }, model_path)
    print(f'Saved flow matching model to file: {model_path}\n')
