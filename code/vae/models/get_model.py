import torch
import numpy as np
from models.models import PNN, DROPOUT_PNN
from models.save_model import save_model
from training.train import train_cvae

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
    # iterate through prior, encoder, and decoder models
    models = []
    for model_param in model_params:
        # extract model path
        model_path = model_param[0]
        #-------------------- Load Models --------------------------------------------------------------------------------
        try:
            # load saved data
            save = torch.load(model_path, weights_only=False)
            model_type=save['model_type']
            print(f'Loading model from: {model_path}')
            # creates PNN from saved data
            if model_type == 'pnn':
                model = PNN(
                    input_dim=save['input_dim'],
                    output_dim=save['output_dim'],
                    hidden_dim=save['hidden_dim']
                )
            elif model_type == 'dropout_pnn':
                model = DROPOUT_PNN(
                    input_dim=save['input_dim'],
                    output_dim=save['output_dim'],
                    hidden_dim=save['hidden_dim'],
                    p=save['p']
                )
            # load weights and biases into MDN
            model.load_state_dict(save['state_dict'])
            model.eval()
            models.append(model)
            # load loss data
            loss_data = np.loadtxt(training_params[-1], skiprows=1)
        #-------------------- Create and Train All Models ---------------------------------------------------------------
        except:
            # create cvae models
            models = []
            for model_param in model_params:
                # check and extract desired model type
                model_type = model_param[1]
                # create PNN from parameters
                if model_type == 'pnn':
                    # find parameters
                    input_dim, output_dim, hidden_dim = model_param[2:]
                    # create model
                    model = PNN(
                        input_dim=input_dim,
                        output_dim=output_dim,
                        hidden_dim=hidden_dim
                    )
                # create dropout PNN from parameters
                elif model_type == 'dropout_pnn':
                    # find parameters
                    input_dim, output_dim, hidden_dim, p = model_param[2:]
                    # create model
                    model = DROPOUT_PNN(
                        input_dim=input_dim,
                        output_dim=output_dim,
                        hidden_dim=hidden_dim,
                        p=p
                    )
                # handle missing key error
                else:
                    raise KeyError(f'Model type "{model_type}" not found.')
                # save model to specified save path, and append it to list
                models.append(model)
            # train models
            print(f'Training CVAE models...')
            loss_fcn, training_loader, epochs, learn_rate, beta_final, warmup_epochs, loss_path = training_params
            loss_data = train_cvae(models, loss_fcn, training_loader, epochs, learn_rate, beta_final, warmup_epochs)
            for i in range(len(models)):
                save_model(models[i], model_params[i][0], model_params[i][1])
            np.savetxt(loss_path, loss_data, header='total_loss \t reconstruction_loss \t kl_divergence_loss')
            print('done.\n')
            # return model and loss data
            return models, loss_data
    print('done.\n')
    return models, loss_data