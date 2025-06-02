import torch
from torch import nn
import torchvision
import torch.nn.functional as F
import copy

class MSTCN(nn.Module):
    def __init__(self, f_dim, out_features, stages=2, layers=9, f_maps=64, causal_conv=True, weights=None):
        self.num_stages = stages
        self.num_layers = layers
        self.num_f_maps = f_maps
        self.dim = f_dim
        self.num_classes = out_features
        self.causal_conv = causal_conv
        print(
            f"num_stages_classification: {self.num_stages}, num_layers: {self.num_layers}, num_f_maps:"
            f" {self.num_f_maps}, dim: {self.dim}")
        super(MSTCN, self).__init__()
        self.stage1 = TCN(self.num_layers,
                          self.num_f_maps,
                          self.dim,
                          self.num_classes,
                          causal_conv=self.causal_conv)
        self.stages = nn.ModuleList([
            copy.deepcopy(
                TCN(self.num_layers,
                    self.num_f_maps,
                    self.num_classes,
                    self.num_classes,
                    causal_conv=self.causal_conv))
            for s in range(self.num_stages - 1)
        ])

        # Load weights if provided
        if weights is not None:
            if isinstance(weights, str):
                # Load weights from a file if a path is given
                weights = torch.load(weights, map_location='cpu')  # Or adjust map_location based on device
            try:
                # Load the state dict into the model
                self.load_state_dict(weights, strict=False)
                print("Weights loaded successfully")
            except Exception as e:
                print(f"Error loading weights: {e}")

    def forward(self, x):
        # Get features and class predictions from the first stage
        out, out_classes = self.stage1(x)
        outputs_features = out.unsqueeze(0)  # Store features
        outputs_classes = out_classes.unsqueeze(0)  # Store class predictions

        # Process subsequent stages
        for s in self.stages:
            out, out_classes = s(F.softmax(out_classes, dim=1))
            outputs_features = torch.cat(
                (outputs_features, out.unsqueeze(0)), dim=0)
            outputs_classes = torch.cat(
                (outputs_classes, out_classes.unsqueeze(0)), dim=0)

        return outputs_features, outputs_classes

    def compute_loss_single_stage(self, output, target):
        loss = F.cross_entropy(output, target)
        return loss

    def compute_smoothing_loss(self, output):
        # Smoothing loss: Penalizes differences between consecutive frames
        diff = output[:, :, 1:] - output[:, :, :-1]
        smoothing_loss = torch.mean(diff ** 2)
        return smoothing_loss

    def compute_loss(self, output, target, smoothing_weight=0.1):
        # Compute loss for all stages
        ce_loss = [self.compute_loss_single_stage(out, target) for out in output]
        ce_loss = sum(ce_loss) / len(ce_loss)

        # Add smoothing loss
        smoothing_loss = sum([self.compute_smoothing_loss(out) for out in output]) / len(output)
        total_loss = ce_loss + smoothing_weight * smoothing_loss

        return total_loss


class TCN(nn.Module):
    def __init__(self, num_layers, num_f_maps, dim, num_classes, causal_conv=True):
        super(TCN, self).__init__()
        self.conv_1x1 = nn.Conv1d(dim, num_f_maps, 1)

        self.layers = nn.ModuleList([
            copy.deepcopy(
                DilatedResidualLayer(2**i,
                                     num_f_maps,
                                     num_f_maps,
                                     causal_conv=causal_conv))
            for i in range(num_layers)
        ])
        self.conv_out_classes = nn.Conv1d(num_f_maps, num_classes, 1)

    def forward(self, x):
        out = self.conv_1x1(x)
        for layer in self.layers:
            out = layer(out)
        out_classes = self.conv_out_classes(out)
        return out, out_classes


class DilatedResidualLayer(nn.Module):
	def __init__(self,
				 dilation,
				 in_channels,
				 out_channels,
				 causal_conv=True,
				 kernel_size=3):
		super(DilatedResidualLayer, self).__init__()
		self.causal_conv = causal_conv
		self.dilation = dilation
		self.kernel_size = kernel_size
		if self.causal_conv:
			self.conv_dilated = nn.Conv1d(in_channels,
										  out_channels,
										  kernel_size,
										  padding=(dilation *
												   (kernel_size - 1)),
										  dilation=dilation)
		else:
			self.conv_dilated = nn.Conv1d(in_channels,
										  out_channels,
										  kernel_size,
										  padding=dilation,
										  dilation=dilation)
		self.conv_1x1 = nn.Conv1d(out_channels, out_channels, 1)
		self.dropout = nn.Dropout()

	def forward(self, x):
		out = F.relu(self.conv_dilated(x))
		if self.causal_conv:
			out = out[:, :, :-(self.dilation * 2)]
		out = self.conv_1x1(out)
		out = self.dropout(out)
		return (x + out)
	
