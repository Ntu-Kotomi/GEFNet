import torch
import os
import argparse
from datasets.crowd import Crowd
# from models.fusion import fusion_model
#from model.model_vgg import fusion_model
#from model.counter import fusion_model
#from Network.DCMFNet import fusion_model
#from models.HDFNet import fusion_model
from models.MulGRU_withoutRes2Net import fusion_model
from utils.evaluation import eval_game, eval_relative
from PIL import Image
import json
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

parser = argparse.ArgumentParser(description='Test')
parser.add_argument('--data-dir', default='./preprocessdata',
                        help='training data directory')
parser.add_argument('--save-dir', default='./pre_model/MGRU-withoutRes2Net/',
                        help='model directory')
parser.add_argument('--model', default='best_model_18.pth'
                    , help='model name')

parser.add_argument('--device', default='0', help='gpu device')
args = parser.parse_args()

if __name__ == '__main__':


    datasets = Crowd(os.path.join(args.data_dir, 'test'), method='test')
    dataloader = torch.utils.data.DataLoader(datasets, 1, shuffle=False,
                                             num_workers=8, pin_memory=True)

    os.environ['CUDA_VISIBLE_DEVICES'] = args.device  # set vis gpu
    device = torch.device('cuda')

    model = fusion_model()
    model.to(device)
    model_path = os.path.join(args.save_dir, args.model)
    checkpoint = torch.load(model_path, device)
    model.load_state_dict(checkpoint)
    model.eval()
    with open('./preprocessdata/dark_list.json') as f:
        dark_list=json.load(f)
    dark_list=[name.split(".json")[0] for name in dark_list]
    print('testing...')
    # Iterate over data.
    game = [0, 0, 0, 0]
    mse = [0, 0, 0, 0]
    game_d = [0, 0, 0, 0]
    mse_d = [0, 0, 0, 0]
    game_l = [0, 0, 0, 0]
    mse_l = [0, 0, 0, 0]
    dark_count=0
    light_count=0
    total_relative_error = 0
    colors = ["blue", "lightgreen","green","lightyellow", "yellow","red"]
    cmap = LinearSegmentedColormap.from_list("mycmap", colors)

    for inputs, target, name in dataloader:
        if type(inputs) == list:
            inputs[0] = inputs[0].to(device)
            inputs[1] = inputs[1].to(device)
        else:
            inputs = inputs.to(device)

        # inputs are images with different sizes
        if type(inputs) == list:
            assert inputs[0].size(0) == 1
        else:
            assert inputs.size(0) == 1, 'the batch size should equal to 1 in validation mode'
        with torch.set_grad_enabled(False):
            outputs = model(inputs)
            excluded_area = outputs[0, 0, :27, :14]
            # outputs,_,_,_ = outputs
            if(name[0] in dark_list):
                print("dark",name, torch.sum(target).item(), torch.sum(outputs).item())
                for L in range(4):
                    abs_error, square_error = eval_game(outputs, target, L)
                    game[L] += abs_error
                    mse[L] += square_error
                    game_d[L] += abs_error
                    mse_d[L] += square_error
                relative_error = eval_relative(outputs, target)
                total_relative_error += relative_error
                dark_count=dark_count+1
            else:
                print("light",name, torch.sum(target).item(), torch.sum(outputs).item())
                for L in range(4):
                    abs_error, square_error = eval_game(outputs, target, L)
                    game[L] += abs_error
                    mse[L] += square_error
                    game_l[L] += abs_error
                    mse_l[L] += square_error
                relative_error = eval_relative(outputs, target)
                total_relative_error += relative_error
                light_count=light_count+1

    # print(type(type(outputs)))

            path = os.path.join('../MGRU_withoutRes2Net',name[0]+'.png')
            img =outputs.data.cpu().numpy()
            img = img.squeeze(0).squeeze(0)
            plt.imsave(path,img, cmap=cmap)
            # img = Image.fromarray(img).convert('L')
            # img.save(path)


    N = len(dataloader)
    game = [m / N for m in game]
    mse = [torch.sqrt(m / N) for m in mse]
    total_relative_error = total_relative_error / N

    log_str = 'Test{}, GAME0 {game0:.2f} GAME1 {game1:.2f} GAME2 {game2:.2f} GAME3 {game3:.2f} ' \
              'MSE {mse:.2f} Re {relative:.4f}, '.\
        format(N, game0=game[0], game1=game[1], game2=game[2], game3=game[3], mse=mse[0], relative=total_relative_error)

    game_d = [m / dark_count for m in game_d]
    mse_d = [torch.sqrt(m / dark_count) for m in mse_d]

    log_str_d = 'Dark{}, GAME0 {game0:.2f} GAME1 {game1:.2f} GAME2 {game2:.2f} GAME3 {game3:.2f} ' \
              'MSE {mse:.2f} '. \
        format(dark_count, game0=game_d[0], game1=game_d[1], game2=game_d[2], game3=game_d[3], mse=mse_d[0])

    game_l = [m / light_count for m in game_l]
    mse_l = [torch.sqrt(m / light_count) for m in mse_l]

    log_str_l = 'Light{}, GAME0 {game0:.2f} GAME1 {game1:.2f} GAME2 {game2:.2f} GAME3 {game3:.2f} ' \
              'MSE {mse:.2f}  '. \
        format(light_count, game0=game_l[0], game1=game_l[1], game2=game_l[2], game3=game_l[3], mse=mse_l[0])

    print(log_str)
    print(log_str_d)
    print(log_str_l)

