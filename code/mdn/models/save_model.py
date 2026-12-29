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
    # save mdn model
    if model_type == 'mdn':
        # save mdn model
        torch.save({
            'model_type': model_type,
            'input_dim': model.input_dim,
            'output_dim': model.output_dim,
            'hidden_dim': model.hidden_dim,
            'low_rank_dim': model.low_rank_dim,
            'num_gauss': model.num_gauss,
            'state_dict': model.state_dict(),
            'loss_data': loss_data
        }, model_path)
    # save deterministic model
    if model_type == 'deterministic':
        # save deterministic model
        torch.save({
            'model_type': model_type,
            'input_dim': model.input_dim,
            'output_dim': model.output_dim,
            'hidden_dim': model.hidden_dim,
            'state_dict': model.state_dict(),
            'loss_data': loss_data
        }, model_path)
    # notify
    print(f'Saved {model_type} model to file: {model_path}\n')