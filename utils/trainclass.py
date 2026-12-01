import torch
import torch.distributed as dist
from torch.autograd import Variable

from utils.loss     import EvaluationMetrics
from utils.utils    import load_statistics
from tqdm           import tqdm
import os
import time
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)
### train step ###       
class Trainer:
    def __init__(self,ddp_model,train_dataloader,test_dataloader,optimizer,loss_object,config,rank,device,world_size,logger,scheduler):
        print("Initializing Trainer...")
        start_time = time.time()
        self.ddp_model        = ddp_model
        self.train_dataloader = train_dataloader
        self.test_dataloader  = test_dataloader

        self.config           = config
        self.rank             = rank # global rank, world_size -1, distinguish each process
        self.device           = device
        self.world_size       = world_size # num GPUs
        # Define the optimizer for the DDP model
        self.optimizer        = optimizer
        self.scheduler        = scheduler
        self.loss_object      = loss_object
        self.logger           = logger

        self.best_loss = float('inf')
        self.patience_counter = 0

        statistics_path = config['dataset']['statistics']['path']
        statistics_values = config['dataset']['statistics']['values']
        self.dataset_stats  = load_statistics(statistics_path,statistics_values)
        init_duration = time.time() - start_time
        print(f"Initialization completed in {init_duration:.2f} seconds.")
                                       
    def train(self):
        total_loss = 0.
        total_soble = 0.
        total_mse  = 0.
        self.ddp_model.train()
        
        for bidx, samples in enumerate(self.train_dataloader):
            # data, target = samples[0].squeeze(0).to(self.local_rank), samples[1].squeeze(0).squeeze(dim=1).to(self.local_rank)
            data, target,_ = samples[0].squeeze(0).to(self.device), samples[1].squeeze(0).to(self.device),samples[2]
            output = self.ddp_model(data)
            soble_loss,mse = self.loss_object(target, output)
            loss = soble_loss + mse
            self.optimizer.zero_grad()
            loss.backward()
            self.optimizer.step()
            total_loss += loss.detach()
            total_soble += soble_loss.detach()
            total_mse += mse.detach()
            if bidx % 50 == 0:
                self.logger.info(f'Train batch [{bidx}/{len(self.train_dataloader)}]: freq loss: {soble_loss:.4f}, mse:{mse:.4f}, total loss:{loss:.4f}',self.rank,True)
            # self.logger.info(f'aggreate loss for batch {bidx}')
        epoch_loss = total_loss / len(self.train_dataloader)  # divide number of batches
        epoch_soble = total_soble / len(self.train_dataloader)
        epoch_mse = total_mse / len(self.train_dataloader)
        return epoch_loss,epoch_soble,epoch_mse
    def test(self):
        self.ddp_model.eval()
      
        total_loss = 0.
        total_mse_loss, total_freq_loss = 0.0, 0.0

        relative_loss_epoch = []
        zncc_epoch = []
        ssim_epoch = []
        matrics_calculation = EvaluationMetrics(postprocess_fn=self.postProcessing)
        with torch.no_grad():
            for bidx, samples in enumerate(self.test_dataloader):
                # data, target = samples[0].squeeze(0).to(self.local_rank), samples[1].squeeze(0).squeeze(dim=1).to(self.local_rank)
                data, target,_ = samples[0].squeeze(0).to(self.device), samples[1].squeeze(0).to(self.device),samples[2]
                pred = self.ddp_model(data)
                soble_loss,mse = self.loss_object(target, pred)

                loss = soble_loss + mse
                # (scalar): local median value, [7 elements]
                metrics = matrics_calculation.evaluate(target, pred)

                relative_loss_epoch.append(metrics['maxrel'])
                zncc_epoch.append(metrics['zncc'])
                ssim_epoch.append(metrics['ssim'])
                total_loss += loss.sum()
                total_mse_loss += mse.sum()
                total_freq_loss += soble_loss.sum()
                if bidx % 50 == 0:
                    self.logger.info(f'Test batch [{bidx}/{len(self.test_dataloader)}]: freq loss: {soble_loss:.4f}, mse:{mse:.4f}, total loss:{loss:.4f}',self.rank,True)
        if dist.is_initialized():
            total_loss_tensor = torch.tensor(total_loss, device=self.device)
            dist.all_reduce(total_loss_tensor, op=dist.ReduceOp.SUM)
            total_loss = total_loss_tensor.item()

            total_mse_tensor = torch.tensor(total_mse_loss, device=self.device)
            dist.all_reduce(total_mse_tensor, op=dist.ReduceOp.SUM)
            total_mse_loss = total_mse_tensor.item()

            total_freq_tensor = torch.tensor(total_freq_loss, device=self.device)
            dist.all_reduce(total_freq_tensor, op=dist.ReduceOp.SUM)
            total_freq_loss = total_freq_tensor.item()

        val_epoch_loss = total_loss / len(self.test_dataloader)
        val_epoch_mse  = total_mse_loss / len(self.test_dataloader)
        val_epoch_soble = total_freq_loss/len(self.test_dataloader)

        # Aggregate other metrics properly
        if dist.is_initialized():
            val_zncc = self.aggregate_metric(torch.stack(zncc_epoch), reduction="mean", gather=True)
            val_ssim = self.aggregate_metric(torch.stack(ssim_epoch), reduction="mean", gather=True)
            val_maxrel = self.aggregate_metric(torch.stack(relative_loss_epoch), reduction="median", gather=True)
        else:
            val_zncc = torch.mean(torch.stack(zncc_epoch))
            val_ssim = torch.mean(torch.stack(ssim_epoch))
            val_maxrel = torch.median(torch.stack(relative_loss_epoch))

        # maxrel in certain rank
        val_maxrel = torch.median(torch.stack(relative_loss_epoch))
        # ssim in certain rank
        val_zncc   = torch.mean(torch.stack(zncc_epoch))
        val_ssim   = torch.mean(torch.stack(ssim_epoch))
        results = {
            'val_loss': val_epoch_loss,
            'val_feature':val_epoch_soble,
            'val_mse':val_epoch_mse,
            'maxrel':val_maxrel,
            'zncc': val_zncc,
            'ssim': val_ssim
        }

        return results
    def run(self):
        stop_signal = torch.tensor([0],device=self.device)
        for epoch in tqdm(range(self.config['model']['epochs']), disable=self.rank != 0):  # Disable tqdm progress bar except for rank 0
            epoch_loss,epoch_soble,epoch_mse = self.train()
            results = self.test() #todo 
            torch.cuda.empty_cache()  # Clear cache after training            

            # Update history on master process
            if self.rank == 0:
                record_values = {
                    'train_loss':epoch_loss,
                    'train_feature':epoch_soble,
                    'train_mse':epoch_mse,
                    'val_loss':results['val_loss'],
                    'val_feature':results['val_feature'],
                    'val_mse':results['val_mse'],
                    'val_maxrel':results['maxrel'],
                    'val_zncc':results['zncc'].cpu().tolist(),
                    'val_ssim': results['ssim'].cpu().tolist()
                }
                self.log_metrics(epoch, record_values)
            if self.scheduler:
                self.scheduler.step()

    def log_metrics(self, epoch, record_values):
        self.logger.info(f"epoch:{epoch}, train_loss:{record_values['train_loss']},"
                            f"train_feature:{record_values['train_feature']},"
                            f"train_mse:{record_values['train_mse']},"
                            f"val_loss:{record_values['val_loss']},"
                            f"val_feature:{record_values['val_feature']},"
                            f"val_mse:{record_values['val_mse']},"
                            f"val_maxrel:{record_values['val_maxrel']},"
                            f"val_zncc:{record_values['val_zncc']},"
                            f"val_ssim:{record_values['val_ssim']}")
        model_path = os.path.join(self.config['output']['save_path'], self.config['output']['model_file'])
        torch.save( {
            'epoch': epoch,
            'model_state_dict':self.ddp_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'schedular_state_dict':self.scheduler.state_dict() if self.scheduler is not None else None,
            'current_maxrel':record_values['val_maxrel'],
        },model_path)

        # self.logger.info(f"Model saved at epoch {epoch}")
        if record_values['val_maxrel'] < self.best_loss:
            self.best_loss = record_values['val_maxrel']
            # self.patience_counter = 0
            model_path = os.path.join(self.config['output']['save_path'], 'best_sofar_'+self.config['output']['model_file'])
            torch.save( {
                'epoch': epoch,
                'model_state_dict':self.ddp_model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
                'schedular_state_dict':self.scheduler.state_dict() if self.scheduler is not None else None,
                'current_maxrel':record_values['val_maxrel'],
            },model_path)
            self.logger.info(f"Model saved at epoch {epoch}\n")

    def postProcessing(self,y):
        if self.config['dataset']['name'] =='mulfreq':
            max_   = self.dataset_stats['intensity']['max']
            min_   = self.dataset_stats['intensity']['min']
            y = y*(max_ - min_)+min_
        else:
            min_   = self.dataset_stats['intensity']['min']
            median = self.dataset_stats['intensity']['median']
            y = y*median + min_
        y = torch.exp(y)
        return y
    def aggregate_metric(self,metric_tensor,reduction='mean',gather=False):
        '''
        Aggregates a given metric tensor across all DDP ranks.

        Args:
            metric_tensor (torch.Tensor): The tensor to aggregate.
            reduction (str): "mean" for averaging, "sum" for summation, "median" for median aggregation.
            gather (bool): Whether to use `all_gather` instead of `all_reduce` (for full dataset statistics).
        Returns:
            torch.Tensor: Aggregated result (scalar).
        '''
        if gather:
            # Gather values from all processes
            gathered_tensors = [torch.zeros_like(metric_tensor) for _ in range(self.world_size)]
            dist.all_gather(gathered_tensors, metric_tensor)
            gathered_tensors = torch.cat(gathered_tensors, dim=0)  # Combine all values

            if reduction == "mean":
                return torch.mean(gathered_tensors)
            elif reduction == "median":
                return torch.median(gathered_tensors)
        else:
            # Directly reduce using sum or mean
            dist.all_reduce(metric_tensor, op=dist.ReduceOp.SUM)
            return metric_tensor / self.world_size
    def per_sample_eval(self):
        self.ddp_model.eval()

        maxrel_data = []
        
        matrics_calculation = EvaluationMetrics(postprocess_fn=self.postProcessing)
        for bidx, (data, target,files) in enumerate(self.test_dataloader):
            data, target = Variable(data.squeeze(0)).to(self.local_rank), Variable(target.squeeze(0)).to(self.local_rank)
            with torch.no_grad():
                pred = self.ddp_model(data)
            if bidx % 50 == 0:
                self.logger.info(f'Test batch [{bidx}/{len(self.train_dataloader)}]')

            maxrels_batch = matrics_calculation.calculate_maxrel(target, pred)
            for i, (maxrel, file) in enumerate(zip(maxrels_batch, files)):
                maxrel_data.append({
                    'maxrel': maxrel.item(),  # Convert tensor to a Python float
                    'file': file  # Store the corresponding file information
                })

        return maxrel_data
