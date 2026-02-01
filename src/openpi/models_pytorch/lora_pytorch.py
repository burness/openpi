import math
import torch
import torch.nn as nn


class LoRAConfig:
    """Configuration for LoRA."""

    def __init__(self,
                 rank: int,
                 alpha: float = 1.0,
                 init_std: float = 0.01,
                 rslora: bool = False,
                 axes: tuple[int, int] = (-2, -1)):
        """Initialize LoRA configuration.
        
        Args:
            rank: LoRA rank.
            alpha: LoRA scaling factor.
            init_std: Standard deviation for LoRA parameter initialization.
            rslora: Enable rank-stabilized LoRA: https://arxiv.org/pdf/2312.03732
            axes: Axes in the weight to apply LoRA to. Should typically be the last two axes.
        """
        self.rank = rank
        self.alpha = alpha
        self.init_std = init_std
        self.rslora = rslora
        self.axes = axes

    @property
    def scaling_value(self) -> float:
        return self.alpha / math.sqrt(self.rank) if self.rslora else self.alpha / self.rank


class LoRALinear(nn.Module):
    """Linear layer with LoRA support."""

    def __init__(self,
                 in_features: int,
                 out_features: int,
                 bias: bool = True,
                 lora_config: LoRAConfig | None = None):
        """Initialize LoRA Linear layer.
        
        Args:
            in_features: Number of input features.
            out_features: Number of output features.
            bias: Whether to include bias term.
            lora_config: LoRA configuration. If None, regular linear layer.
        """
        super().__init__()
        
        self.linear = nn.Linear(in_features, out_features, bias=bias)
        self.lora_config = lora_config
        
        if lora_config is not None:
            # Setup LoRA parameters
            self.lora_A = nn.Linear(in_features, lora_config.rank, bias=False)
            self.lora_B = nn.Linear(lora_config.rank, out_features, bias=False)
            
            # Initialize LoRA parameters
            nn.init.normal_(self.lora_A.weight, std=lora_config.init_std)
            nn.init.zeros_(self.lora_B.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with LoRA."""
        result = self.linear(x)
        
        if self.lora_config is not None:
            lora = self.lora_B(self.lora_A(x))
            result = result + lora * self.lora_config.scaling_value
        
        return result


def convert_linear_to_lora(module: nn.Module, lora_config: LoRAConfig) -> nn.Module:
    """Convert linear layers in a module to LoRA layers."""
    for name, child in list(module.named_children()):
        if isinstance(child, nn.Linear):
            # Create LoRA layer
            lora_linear = LoRALinear(
                child.in_features,
                child.out_features,
                child.bias is not None,
                lora_config
            )
            
            # Copy weights from original linear layer
            lora_linear.linear.weight.data.copy_(child.weight.data)
            if child.bias is not None:
                lora_linear.linear.bias.data.copy_(child.bias.data)
            
            # Replace original layer with LoRA layer
            setattr(module, name, lora_linear)
        else:
            # Recursively convert child modules
            convert_linear_to_lora(child, lora_config)
    return module


def apply_lora_to_model(model: nn.Module, 
                       lora_config: LoRAConfig, 
                       target_modules: list[str] = ["q_proj", "k_proj", "v_proj", "o_proj", "up_proj", "down_proj"]) -> nn.Module:
    """Apply LoRA to specific modules in a model.
    
    Args:
        model: Model to apply LoRA to.
        lora_config: LoRA configuration.
        target_modules: List of module names to apply LoRA to.
    
    Returns:
        Model with LoRA applied to target modules.
    """
    for name, child in model.named_modules():
        if any(target in name.split('.')[-1] for target in target_modules):
            if isinstance(child, nn.Linear):
                # Create LoRA layer
                lora_linear = LoRALinear(
                    child.in_features,
                    child.out_features,
                    child.bias is not None,
                    lora_config
                )
                
                # Copy weights from original linear layer
                lora_linear.linear.weight.data.copy_(child.weight.data)
                if child.bias is not None:
                    lora_linear.linear.bias.data.copy_(child.bias.data)
                
                # Replace original layer with LoRA layer
                # Get parent module
                parent_name = '.'.join(name.split('.')[:-1])
                module_name = name.split('.')[-1]
                if parent_name:
                    parent = model.get_submodule(parent_name)
                else:
                    parent = model
                setattr(parent, module_name, lora_linear)
    return model


def freeze_non_lora_parameters(model: nn.Module) -> nn.Module:
    """Freeze all parameters except LoRA parameters."""
    for name, param in model.named_parameters():
        if "lora_A" not in name and "lora_B" not in name:
            param.requires_grad = False
    return model


def unfreeze_all_parameters(model: nn.Module) -> nn.Module:
    """Unfreeze all parameters."""
    for param in model.parameters():
        param.requires_grad = True
    return model