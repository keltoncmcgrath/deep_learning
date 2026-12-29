import torch

def save_model(model, model_path, model_type, loss_data):
    '''
    Saves model data into a .pth file to load later
    
    Args:
        model: pytorch nn model
        model_path: path to model save data
        model_type: string of the model type
        loss_data: loss data recorded during training
        
    '''
    # save PNN model
    if model_type == 'pnn':
        # save PNN model
        torch.save({
            'model_type': model_type,
            'input_dim': model.input_dim,
            'output_dim': model.output_dim,
            'hidden_dim': model.hidden_dim,
            'state_dict': model.state_dict(),
            'loss_data': loss_data
        }, model_path)
    # save dropout PNN model
    if model_type == 'dropout_pnn':
        # save dropout PNN model
        torch.save({
            'model_type': model_type,
            'input_dim': model.input_dim,
            'output_dim': model.output_dim,
            'hidden_dim': model.hidden_dim,
            'p': model.p,
            'state_dict': model.state_dict(),
            'loss_data': loss_data
        }, model_path)
    # notify
    print(f'Saved {model_type} model to file: {model_path}\n')