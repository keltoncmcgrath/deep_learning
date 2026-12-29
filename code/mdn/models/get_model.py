import torch
from models.models import MDN, Deterministic
from models.save_model import save_model
from training.train import train_model

def load_model(model_params, training_params):
    '''
    Tries to load NN model, including trained weights, from .pth file.
    If no file exists, then a new model is created and trained.
    
    Args:
        model_params: array like object holdong model parameters
            (model_path, model_type, input_dim, output_dim, hidden_dim, low_rank_dim, num_gauss)
        training_params: array like object holding training parameters
            (loss_fcn, training_loader, epochs, learn_rate)
    
    Returns:
        model: Torch NN model
        loss_data: Mean loss values during training
    '''
    # extract model path
    model_path = model_params[0]
    # tries to load model from file
    try:
        # load saved data
        save = torch.load(model_path, weights_only=False)
        model_type=save['model_type']
        print(f'Loading model from: {model_path}')
        # create mdn from saved data
        if model_type == 'mdn':
            model = MDN(
                input_dim=save['input_dim'],
                output_dim=save['output_dim'],
                hidden_dim=save['hidden_dim'],
                low_rank_dim=save['low_rank_dim'],
                num_gauss=save['num_gauss']
            )
        # creates deterministic model from saved data
        elif model_type == 'deterministic':
            model = Deterministic(
                input_dim=save['input_dim'],
                output_dim=save['output_dim'],
                hidden_dim=save['hidden_dim']
            )
        # load loss values from saved data
        loss_data = save['loss_data']
        # load weights and biases into MDN
        model.load_state_dict(save['state_dict'])
        model.eval()
        # return mdn
        print('done.\n')
        return model, loss_data
    # creates and trains new model if one does not exist already
    except:
        # check and extract desired model type
        model_type = model_params[1]
        print(f'Training new {model_type} model...')
        # create mdn from model parameters
        if model_type == 'mdn':
            # find parameters
            input_dim, output_dim, hidden_dim, low_rank_dim, num_gauss = model_params[2:]
            # create model
            model = MDN(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dim=hidden_dim,
                low_rank_dim=low_rank_dim,
                num_gauss=num_gauss
            )
        # create deterministic model from parameters
        elif model_type == 'deterministic':
            # find parameters
            input_dim, output_dim, hidden_dim = model_params[2:]
            # create model
            model = Deterministic(
                input_dim=input_dim,
                output_dim=output_dim,
                hidden_dim=hidden_dim
            )
        # train model
        loss_fcn, training_loader, epochs, learn_rate = training_params
        loss_data = train_model(model, loss_fcn, training_loader, epochs, learn_rate)
        print('\ndone.')
        # save model to specified save path
        save_model(model, model_path, model_type, loss_data)
        # return model and loss data
        return model, loss_data