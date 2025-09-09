import numpy as np
import tqdm

"""
Init
"""
def _calculate_fan_in_and_fan_out(tensor: np.ndarray) -> tuple[int, int]:
    dimensions = len(tensor.shape)
    if dimensions < 2:
        raise ValueError(
            "Fan in and fan out can not be computed for tensor with fewer than 2 dimensions"
        )

    num_input_fmaps = tensor.shape[1]
    num_output_fmaps = tensor.shape[0]
    receptive_field_size = 1
    if len(tensor.shape) > 2:
        # math.prod is not always available, accumulate the product manually
        # we could use functools.reduce but that is not supported by TorchScript
        for s in tensor.shape[2:]:
            receptive_field_size *= s
    fan_in = num_input_fmaps * receptive_field_size
    fan_out = num_output_fmaps * receptive_field_size

    return fan_in, fan_out

def uniform_he(weight: np.ndarray):
    # Assumes weight is used in a transposed manner (X @ W.T)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(weight)
    limit = np.sqrt(6 / fan_in)
    return np.random.uniform(-limit, limit, size=weight.shape).astype(np.float32)


def uniform_lecun(weight: np.ndarray):
    # Assumes weight is used in a transposed manner (X @ W.T)
    fan_in, fan_out = _calculate_fan_in_and_fan_out(weight)
    limit = np.sqrt(1 / fan_in)
    return np.random.uniform(-limit, limit, size=weight.shape).astype(np.float32)

"""
Core Module System
"""

class Parameter:
    """
    A wrapper for a numpy array that is a trainable parameter of a module.
    It holds both the parameter data and its corresponding gradient.
    """
    def __init__(self, data: np.ndarray):
        self.data = data
        self.grad = np.zeros_like(data)

class Module:
    """
    Abstract base class for a neural network layer.
    """
    def __init__(self):
        """
        Initializes the layer. Layers with parameters (like Linear) will
        initialize their weights and biases here.
        """
        # Cache for storing values from the forward pass needed for the backward pass
        self.cache = {}
        # Gradients for parameters (if any)
        self.grads = {}
        # Train test
        self._train = True

    def train(self):
        self._train = True
        for m in self.modules():
            m._train = True
    
    def eval(self):
        self._train = False
        for m in self.modules():
            m._train = False
            
    def forward(self, input_data):
        """
        Performs the forward pass.
        Should be implemented by subclasses.
        """
        raise NotImplementedError

    def backward(self, upstream_gradient):
        """
        Performs the backward pass.
        Should be implemented by subclasses.
        """
        raise NotImplementedError

    def __call__(self, *args, **kwargs):
        """
        IMPROVEMENT: Allows calling the module like a function, e.g., `model(x)`,
        which is a convenient alias for `model.forward(x)`.
        """
        return self.forward(*args, **kwargs)
    
    def modules(self):
        """
        IMPROVEMENT: Returns an iterator over all modules in the network,
        starting with this one. This is a recursive generator.
        """
        yield self
        # This introspection-based discovery is key to making the framework modular.
        # It finds any attribute that is itself a Module.
        for attr in self.__dict__.values():
            if isinstance(attr, Module):
                yield from attr.modules()
                
    def parameters(self):
        """
        IMPROVEMENT: Returns a list of all parameters (as numpy arrays)
        in the network. This is also recursive.
        """
        params = []
        for attr in self.__dict__.values():
            # Add own params
            if isinstance(attr, Parameter):
                params.append(attr)
            # Add sublayer params
            elif isinstance(attr, Module):
                params.extend(attr.parameters())
        return params
    
    
    def named_parameters(self, layer_name=None):
        """
        IMPROVEMENT: Returns a list of all parameters (as numpy arrays)
        in the network. This is also recursive.
        """
        params = {}
        prefix = layer_name + '.' if layer_name else ''
        
        for key, attr in self.__dict__.items():
            # Add own params
            if isinstance(attr, Parameter):
                params[prefix + self.__class__.__name__ + '.' + key]=attr
                
            # Add sublayer params
            if isinstance(attr, Module):
                params.update(attr.named_parameters(prefix+key))
        return params


    def zero_grad(self, set_to_none=True):
        """
        IMPROVEMENT: Clears the gradients of all parameters in this module
        and all its sub-modules.
        """
        # Set to 0
        for p in self.parameters():
            p.grad.fill(0)
            
    def save_weights(self, filename):
        state_dict = {}
        for key, param in self.named_parameters().items():
            state_dict[key] = param.data
        
        np.savez(filename, **state_dict)

    def load_weights(self, filename):
        try:
            # Load the dictionary of arrays from the .npz file
            state_dict = np.load(filename)
            
            self._load_weights(state_dict)
                
        except FileNotFoundError:
            print(f"Error: Weight file not found at {filename}")
            
        except Exception as e:
            print(f"An error occurred while loading weights: {e}")
            
    def _load_weights(self, state_dict: dict):
        for key, param in state_dict.items():
            self.named_parameters()[key].data = param

"""
Neural Network Layers
"""

class Linear(Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        
        # Params        
        self.weight = Parameter(uniform_lecun(np.empty((output_dim, input_dim)))) # [D_out, D_in]
        limit = np.sqrt(1 / input_dim)
        self.bias = Parameter(np.random.uniform(-limit, limit, size=(output_dim)).astype(np.float32)) # [D_out]

    def forward(self, X: np.ndarray):
        # X [N, D_in]
        self.cache['X'] = X
        
        # Z [N, D_out]
        Z = X @ self.weight.data.T + self.bias.data
        
        return Z
        
    def backward(self, upstream_gradient: np.ndarray):
        #upstream_gradient [N, D_out]
        
        # retrieve X [N, D_in]
        X = self.cache['X']
        
        # Compute gradient for the current layer
        # dL/dW = dL/dZ * dZ/dW
        self.weight.grad = upstream_gradient.T @ X # [D_out, D_in]
        # dL/db = dL/DZ * dZ/db
        self.bias.grad = np.sum(upstream_gradient, axis=0) # [D_out]
        
        # Compute gradient to pass to the previous layer
        # dL/dX = dL/dZ * dZ/dX
        downstream_gradient = upstream_gradient @ self.weight.data # [N, D_in]
        
        return downstream_gradient

class ReLU(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, X: np.ndarray):
        # X [N, D]
        self.cache['X'] = X
        
        return np.maximum(0, X)
            
    def backward(self, upstream_gradient: np.ndarray):       
        # retrieve X [N, D]
        X = self.cache['X']
        
        # Compute gradient of loss 
        # dL/dX = dL/dZ * dZ/dX
        downstream_gradient = (X > 0) * upstream_gradient
        
        return downstream_gradient

class Flatten(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, X: np.ndarray):
        self.cache['original_shape'] = X.shape
        return X.reshape(X.shape[0], -1)
            
    def backward(self, upstream_gradient: np.ndarray):
        original_shape = self.cache['original_shape']
        return upstream_gradient.reshape(original_shape)

class Conv2d(Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
    ):
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
        # Params
        self.weight = Parameter(uniform_lecun(np.empty((out_channels, in_channels, kernel_size, kernel_size))))
        fan_in, _ = _calculate_fan_in_and_fan_out(self.weight.data)
        limit = 1 / np.sqrt(fan_in)
        self.bias = Parameter(np.random.uniform(-limit, limit, size=(out_channels)).astype(np.float32)) # [D_out]
        
    def forward(self, X: np.ndarray):
        # Check input
        self.n_dim = X.ndim
        if X.ndim == 3:
            X = X[np.newaxis, :, :, :]
        
        if X.ndim != 4:
            raise ValueError("Input must be [N, C, H, W] or [C, H, W] shape")
        
        N, C, H, W = X.shape
        
        if C != self.in_channels:
            raise ValueError(f"Input has {C} channels, expected {self.in_channels}")
        
        # Output size
        H_out = (H - self.kernel_size + 2 * self.padding) // self.stride + 1
        W_out = (W - self.kernel_size + 2 * self.padding) // self.stride + 1
                
        # Output 
        output = np.zeros((N, self.out_channels, H_out, W_out), dtype=np.float32)
        
        # Padding [N, C_in, H, W]
        X_padded = np.pad(X, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)))
        self.cache['X_padded'] = X_padded      

        # Broadcast 
        X_padded = X_padded[:, None, :, :, :]           # [N, 1, C_in, H, W]
        weight = self.weight.data[None, :, :, :, :]     # [1, C_out, C_in, K, K]
        
        # Convolution
        for h in range(H_out):
            for w in range(W_out):
                h_start = h * self.stride
                w_start = w * self.stride
                h_end = h_start + self.kernel_size
                w_end = w_start + self.kernel_size
                
                output[..., h, w] = np.sum(X_padded[..., h_start:h_end, w_start:w_end] * weight, axis=(-3, -2, -1)) + self.bias.data

        # Remove leading dimension
        if self.n_dim == 3:
            output = output.squeeze(0)

        return output
    
    def backward(self, upstream_gradient: np.ndarray):
        # Check input
        n_dim = upstream_gradient.ndim
        if n_dim != self.n_dim:
            raise ValueError(f"Input has {n_dim} dimensions, expected {self.n_dim}")
        
        if upstream_gradient.ndim == 3:
            upstream_gradient = upstream_gradient[np.newaxis, :, :, :]

        if upstream_gradient.ndim != 4:
            raise ValueError("upstream_gradient must be [N, C, H, W] or [C, H, W] shape")

        N, C_out, H_out, W_out = upstream_gradient.shape
        
        if C_out != self.out_channels:
            raise ValueError(f"Input has {C_out} channels, expected {self.out_channels}")
        
        # Load padded input [N, C_in, H, W]
        X_padded = self.cache['X_padded']
        downstream_gradient = np.zeros_like(X_padded)                   # [N, C_in, H, W]

        # Broadcast
        X_padded = X_padded[:, None, :, :, :]                           # [N, 1, C_in, H, W]
        weight = self.weight.data[None, :, :, :, :]                     # [1, C_out, C_in, K, K]
        weight_grad = np.zeros_like(weight)                             # [1, C_out, C_in, K, K]

        # Compute gradient
        for h in range(H_out):
            for w in range(W_out):
                h_start = h * self.stride
                w_start = w * self.stride
                h_end = h_start + self.kernel_size
                w_end = w_start + self.kernel_size
                
                # grad [N, C_out, H_out, W_out] -> [N, C_out, 1, 1, 1]
                upstream_grad_pixel = upstream_gradient[..., h, w][..., None, None, None]
                
                # receptive field [N, 1, C_in, H_in, W_in] -> [N, 1, C_in, K, K]
                receptive_field = X_padded[..., h_start:h_end, w_start:w_end]
                
                # Weight [1, C_out, C_in, K, K]
                weight_grad += np.sum(receptive_field * upstream_grad_pixel, axis=0, keepdims=True)
                
                # Input [N, C_in, H_in, W_in] -> [N, C_in, K, K]
                downstream_gradient[..., h_start:h_end, w_start:w_end] += np.sum(weight * upstream_grad_pixel, axis=1)
        
        # Parameter gradient
        self.weight.grad += weight_grad.squeeze(0)
        self.bias.grad += np.sum(upstream_gradient, axis=(0, 2, 3))
        
        # Remove padding
        downstream_gradient = downstream_gradient[..., self.padding:-self.padding, self.padding:-self.padding]

        # Remove leading dimension
        if self.n_dim == 3:
            downstream_gradient = downstream_gradient.squeeze(0)
        
        return downstream_gradient


class Sequential(Module):
    """
    IMPROVEMENT: A container module that chains layers together sequentially.
    This removes the need for custom MLP classes for simple stacks.
    """
    def __init__(self, *layers):
        super().__init__()
        # Store layers in a list to maintain order
        self.layers = list(layers)
        # Register layers as attributes so `modules()` can find them
        for i, layer in enumerate(self.layers):
            setattr(self, f'layer_{i}', layer)

    def forward(self, X: np.ndarray):
        """Passes the input through each layer in order."""
        for layer in self.layers:
            X = layer(X) # Use the __call__ method
        return X

    def backward(self, upstream_gradient: np.ndarray):
        """Passes the gradient through each layer in reverse order."""
        for layer in reversed(self.layers):
            upstream_gradient = layer.backward(upstream_gradient)
        return upstream_gradient


class Dropout(Module):
    def __init__(self, p: float):
        super().__init__()
        if p < 0 or p > 1:
            raise ValueError("Dropout probability has to be between 0 and 1, but got {}".format(p))
        self.p = p
        
    def forward(self, X: np.ndarray):
        if self._train:
            self.cache['mask'] = (np.random.rand(*X.shape) > self.p)
            
            if self.p == 1.0:
                return np.zeros_like(X)
                        
            return (X * self.cache['mask']) / (1.0 - self.p)
        else:
            return X

    def backward(self, upstream_gradient: np.ndarray):
        if self._train:
            if self.p == 1.0:
                return np.zeros_like(upstream_gradient)
            
            return upstream_gradient * self.cache['mask'] / (1.0 - self.p)
        else:
            return upstream_gradient


class MaxPool2d(Module):
    def __init__(
        self,
        kernel_size: int,
        stride: int | None = None,
        padding: int = 0,
    ):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        
    def forward(self, X: np.ndarray):
        if X.ndim != 4:
            raise ValueError(f"Input must be [N, C, H, W]")
        
        N, C, H, W = X.shape
        
        # Padding
        X_padded = np.pad(X, ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)))
        self.cache['X'] = X_padded

        # Output
        H_out = (H - self.kernel_size + 2 * self.padding) // self.stride + 1
        W_out = (W - self.kernel_size + 2 * self.padding) // self.stride + 1
        output = np.zeros((N, C, H_out, W_out), dtype=np.float32)
        
        # Argmax indices [N, C, H_out, W_out]
        X_argmax = np.zeros_like(output, dtype=np.int32)
        
        # Max pool
        for h in range(H_out):
            for w in range(W_out):
                h_start = h * self.stride
                w_start = w * self.stride
                h_end = h_start + self.kernel_size
                w_end = w_start + self.kernel_size
                
                receptive_field = X_padded[..., h_start:h_end, w_start:w_end]               # [N, C, K, K]
                argmax_indices = np.argmax(receptive_field.reshape(N, C, -1), axis=-1)      # [N, C]
                
                output[..., h, w] = np.max(X_padded[..., h_start:h_end, w_start:w_end], axis=(2, 3))
                X_argmax[..., h, w] = argmax_indices
        
        self.cache['X_argmax'] = X_argmax
        
        return output
        
    def backward(self, upstream_gradient: np.ndarray):
        if upstream_gradient.ndim != 4:
            raise ValueError(f"Input must be [N, C, H, W]")
        
        N, C, H_out, W_out = upstream_gradient.shape
        
        X_padded = self.cache['X']                          # [N, C, H_in, H_in] with padding
        X_argmax = self.cache['X_argmax']                   # [N, C, H_out, W_out]
        downstream_gradient = np.zeros_like(X_padded)       # [N, C, H_in, H_in] with padding
        
        for h in range(H_out):
            for w in range(W_out):
                h_start = h * self.stride
                w_start = w * self.stride
                h_end = h_start + self.kernel_size
                w_end = w_start + self.kernel_size

                # Receptive field
                receptive_field = downstream_gradient[..., h_start:h_end, w_start:w_end] 
                
                # Argmax index 
                argmax_indices = X_argmax[..., h, w]
                n_indices, c_indices = np.indices(argmax_indices.shape)
                argmax_x, argmax_y = np.unravel_index(argmax_indices, (self.kernel_size, self.kernel_size))
                
                # Update downstream gradient
                receptive_field[n_indices, c_indices, argmax_x, argmax_y] = upstream_gradient[..., h, w]
                
        
        return downstream_gradient
        


"""
Normalisation
"""

class LayerNorm(Module):
    """
    Implements Layer Normalization for a 2D input of shape (N, D).

    This layer normalizes its inputs to have a mean of 0 and a variance of 1
    over the feature dimension for each data point in the batch independently.
    It then scales and shifts the result using learnable parameters, gamma and beta.
    """
    def __init__(
        self, 
        normalized_shape: int | tuple[int, ...],
        eps: float = 1e-5,
        elementwise_affine: bool = True
    ):
        super().__init__()
        if isinstance(normalized_shape, int):
            normalized_shape = (normalized_shape,)
        self.normalized_shape = normalized_shape

        self.eps = eps
        self.elementwise_affine = elementwise_affine

        if self.elementwise_affine:
            self.gamma = Parameter(np.ones(self.normalized_shape, dtype=np.float32))  # Corresponds to gamma
            self.beta = Parameter(np.zeros(self.normalized_shape, dtype=np.float32))   # Corresponds to beta
        else:
            # Register as None if not used, so they don't appear in parameters()
            self.gamma = None
            self.beta = None

    def forward(self, X: np.ndarray):
        """
        Performs the forward pass for Batch Normalization.

        The behavior differs between training and evaluation modes.
        - In training mode, it uses the current batch's mean and variance.
        - In evaluation mode, it uses the stored running mean and variance.
        """
        # 1. Validate input shape and determine normalization axes
        input_shape = X.shape
        norm_dims_len = len(self.normalized_shape)
        if self.normalized_shape != input_shape[-norm_dims_len:]:
            raise ValueError(f"Input shape must end with {self.normalized_shape}")
        
        # The axes to perform normalization on. E.g., for input (N, C, H, W) and
        # normalized_shape=(C, H, W), the axes will be (1, 2, 3).
        self.norm_axes = tuple(range(X.ndim - norm_dims_len, X.ndim))
        
        # 2. Calculate the mean and BIASED variance of the current batch
        layer_mean = np.mean(X, axis=self.norm_axes, keepdims=True)
        layer_var = np.var(X, axis=self.norm_axes, ddof=0, keepdims=True) # population variance
            
        # 3. Normalize 
        x_centered = X - layer_mean
        std_inv = 1.0 / np.sqrt(layer_var + self.eps)
        x_normalized = x_centered * std_inv
        
        self.cache['x_normalized'] = x_normalized
        self.cache['x_centered'] = x_centered
        self.cache['std_inv'] = std_inv
        
        # 4. Scale and shift the normalized output
        output = x_normalized
        if self.elementwise_affine:
            output = self.gamma.data * x_normalized + self.beta.data
        
        return output
    
    def backward(self, upstream_gradient: np.ndarray):
        """
        Performs the backward pass for Batch Normalization.
        The backward pass logic does not change, as it's derived from the
        normalization step, which still uses the biased variance.
        """        
        num_elements = np.prod(self.normalized_shape)
        
        # Retrieve cached values from the forward pass
        x_normalized = self.cache['x_normalized']
        x_centered = self.cache['x_centered']
        std_inv = self.cache['std_inv']
        
        # --- Calculate Gradients for Learnable Parameters (gamma and beta) ---
        if self.elementwise_affine:
            batch_axes = tuple(range(upstream_gradient.ndim - len(self.normalized_shape)))
            
            # 1. Gradient of the loss with respect to beta (dL/dbeta)
            self.beta.grad = np.sum(upstream_gradient, axis=batch_axes)

            # 2. Gradient of the loss with respect to gamma (dL/dgamma)
            self.gamma.grad = np.sum(upstream_gradient * x_normalized, axis=batch_axes)

            d_x_normalized = upstream_gradient * self.gamma.data

        else:
            d_x_normalized = upstream_gradient
        
        # --- Calculate Gradient to Pass Downstream (dL/dX) ---

        # 3. Backpropagate through the normalization step
        # Gradient of the loss with respect to the (biased) variance
        d_var = np.sum(d_x_normalized * x_centered * -0.5 * (std_inv**3), axis=self.norm_axes, keepdims=True) # Total variance over the normed layers
        
        # 5. x_centered
        d_x_centered1 = d_x_normalized * std_inv
        d_x_centered2 = d_var * 2 * x_centered / num_elements
        d_x_centered = d_x_centered1 + d_x_centered2
        d_mean = -1 * np.sum(d_x_centered, axis=self.norm_axes, keepdims=True) # [D]
        
        # 6. x 
        downstream_gradient = d_mean / num_elements + d_x_centered
        
        return downstream_gradient


class GroupNorm(Module):
    def __init__(
        self,
        num_groups: int,
        num_channels: int,
        eps: float = 1e-5,
        affine: bool = True
    ):
        super().__init__()
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps
        self.affine = affine

        if self.affine:
            # Per-channel parameters
            self.gamma = Parameter(np.ones(self.num_channels, dtype=np.float32))  # Corresponds to gamma
            self.beta = Parameter(np.zeros(self.num_channels, dtype=np.float32))   # Corresponds to beta
        else:
            # Register as None if not used, so they don't appear in parameters()
            self.gamma = None
            self.beta = None

    def forward(self, X: np.ndarray):
        """
        Performs the forward pass for Group Normalization.

        The behavior differs between training and evaluation modes.
        - In training mode, it uses the current batch's mean and variance.
        - In evaluation mode, it uses the stored running mean and variance.
        """
        # 1. Validate input shape and determine normalization axes
        # input must be [N, C, *]
        input_shape = X.shape
        N, C = input_shape[:2]
        spatial_dims = input_shape[2:]
        if C != self.num_channels:
            raise ValueError(f"Input shape must start with [N, {self.num_channels}]")
        
        # 2. Reshape for grouping: (N, C, H, W) -> (N, G, C/G, H, W)
        G = self.num_groups
        X_grouped = X.reshape(N, G, self.num_channels // G, *spatial_dims)
                
        # 3. Calculate the mean and BIASED variance of the current batch
        norm_axes = tuple(range(2, X_grouped.ndim))
        layer_mean = np.mean(X_grouped, axis=norm_axes, keepdims=True)          # [N, G, *]
        layer_var = np.var(X_grouped, axis=norm_axes, ddof=0, keepdims=True)    # [N, G, *]
            
        # 3. Normalize (N, G, C/G, H, W)
        x_centered = X_grouped - layer_mean
        std_inv = 1.0 / np.sqrt(layer_var + self.eps)
        x_normalized_grouped = x_centered * std_inv
        
        # 4. Reshape to original
        x_normalized = x_normalized_grouped.reshape(input_shape)
        
        # 5. Cache
        self.cache['x_normalized_grouped'] = x_normalized_grouped
        self.cache['x_centered'] = x_centered
        self.cache['std_inv'] = std_inv
        self.cache['input_shape'] = input_shape

        # 4. Scale and shift the normalized output
        output = x_normalized
        if self.affine:
            # Reshape gamma and beta for broadcasting: (C,) -> (1, C, 1, 1, ...)
            affine_shape = (1, C) + (1,) * len(spatial_dims)
            gamma_reshaped = self.gamma.data.reshape(affine_shape)
            beta_reshaped = self.beta.data.reshape(affine_shape)
            output = gamma_reshaped * output + beta_reshaped
                
        return output
    
    def backward(self, upstream_gradient: np.ndarray):
        """
        Performs the backward pass for Group Normalization.
        The backward pass logic does not change, as it's derived from the
        normalization step, which still uses the biased variance.
        """
        # 1. Validate input shape and determine normalization axes
        # input must be [N, C, *]
        input_shape = self.cache['input_shape']
        N, C = input_shape[:2]
        spatial_dims = input_shape[2:]

        if input_shape != upstream_gradient.shape:
            raise ValueError(f"Grad shape does not match input shape")      
        
        # Retrieve cached values from the forward pass (N, G, C/G, *)
        x_normalized_grouped = self.cache['x_normalized_grouped']  
        x_centered = self.cache['x_centered']           
        std_inv = self.cache['std_inv']
                         
        num_elements = x_normalized_grouped.shape[2] * np.prod(spatial_dims)
        
        # --- Calculate Gradients for Learnable Parameters (gamma and beta) ---
        if self.affine:
            norm_axes = (0,) + tuple(range(2, upstream_gradient.ndim))
            
            # 1. Gradient of the loss with respect to beta (dL/dbeta)
            self.beta.grad = np.sum(upstream_gradient, axis=norm_axes)

            # 2. Gradient of the loss with respect to gamma (dL/dgamma)
            self.gamma.grad = np.sum(upstream_gradient * x_normalized_grouped.reshape(input_shape), axis=norm_axes)

            # [N, C]
            d_x_normalized = upstream_gradient * self.gamma.data.reshape((1, C) + (1,) * len(spatial_dims))

        else:
            d_x_normalized = upstream_gradient
        
        # --- Calculate Gradient to Pass Downstream (dL/dX) ---
        d_x_normalized_grouped = d_x_normalized.reshape(x_normalized_grouped.shape)

        # 3. Backpropagate through the normalization step
        # Gradient of the loss with respect to the (biased) variance
        norm_axes = tuple(range(2, x_normalized_grouped.ndim))
        d_var = np.sum(d_x_normalized_grouped * x_centered * -0.5 * (std_inv**3), axis=norm_axes, keepdims=True) # [N, G, *]
        
        # 5. x_centered
        d_x_centered1 = d_x_normalized_grouped * std_inv            # [N, G, C/G, *]
        d_x_centered2 = d_var * 2 * x_centered / num_elements       # [N, G, C/G, *]
        d_x_centered = d_x_centered1 + d_x_centered2                # [N, G, C/G, *]
        d_mean = -1 * np.sum(d_x_centered, axis=norm_axes, keepdims=True) # [N, G, *]
        
        # 6. x 
        downstream_gradient = d_mean / num_elements + d_x_centered
        
        return downstream_gradient.reshape(input_shape)


class BatchNorm1d(Module):
    """
    Implements Batch Normalization for a 2D input of shape (N, D).

    This layer normalizes its inputs to have a mean of 0 and a variance of 1
    over the batch dimension. It then scales and shifts the result using
    learnable parameters, gamma and beta. This implementation matches PyTorch's
    behavior regarding biased/unbiased variance.
    """
    def __init__(
        self, 
        num_features: int,
        momentum: float = 0.1,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.num_features = num_features # D
        
        # Learning parameters
        self.gamma = Parameter(np.ones(num_features, dtype=np.float32))
        self.beta = Parameter(np.zeros(num_features, dtype=np.float32))
        
        # Non parameter states
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)

    def forward(self, X: np.ndarray):
        """
        Performs the forward pass for Batch Normalization.

        The behavior differs between training and evaluation modes.
        - In training mode, it uses the current batch's mean and variance.
        - In evaluation mode, it uses the stored running mean and variance.
        """
        if X.ndim != 2 or X.shape[1] != self.num_features:
            raise ValueError(f"Input must be [N, {self.num_features}] shape")
        
        N = X.shape[0]
        
        if self._train:
            # --- Training Mode ---
            # 1. Calculate the mean and BIASED variance of the current batch
            batch_mean = np.mean(X, axis=0)
            batch_var = np.var(X, axis=0, ddof=0) # population variance
            
            # 2. Normalize the batch
            x_centered = X - batch_mean
            std_inv = 1.0 / np.sqrt(batch_var + self.eps)
            x_normalized = x_centered * std_inv
            
            # 3. Update the running mean and variance using momentum
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * batch_mean
            
            # 4. Update running variance using the UNBIASED variance estimate
            # This is the key change to match PyTorch.
            if N > 1:
                # ddof=1 divides by N-1, giving the unbiased sample variance.
                batch_var_unbiased = np.var(X, axis=0, ddof=1) # sample variance
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * batch_var_unbiased
            # If N=1, variance is 0, and we don't update running_var.

            # 4. Cache necessary values for the backward pass
            # The backward pass depends on the biased variance used for normalization.
            self.cache['x_normalized'] = x_normalized
            self.cache['x_centered'] = x_centered
            self.cache['std_inv'] = std_inv
        
        else:
            # --- Evaluation Mode ---
            # Use the stored running statistics for normalization
            x_centered = X - self.running_mean
            std_inv = 1.0 / np.sqrt(self.running_var + self.eps)
            x_normalized = x_centered * std_inv
            
        # 5. Scale and shift the normalized output
        # This happens in both training and evaluation modes
        output = self.gamma.data * x_normalized + self.beta.data
        return output
    
    def backward(self, upstream_gradient: np.ndarray):
        """
        Performs the backward pass for Batch Normalization.
        The backward pass logic does not change, as it's derived from the
        normalization step, which still uses the biased variance.
        """
        # Upstream gradient has shape [N, D]
        N, D = upstream_gradient.shape
        
        # Retrieve cached values from the forward pass
        x_normalized = self.cache['x_normalized']
        x_centered = self.cache['x_centered']
        std_inv = self.cache['std_inv']
        
        # --- Calculate Gradients for Learnable Parameters (gamma and beta) ---

        # 1. Gradient of the loss with respect to beta (dL/dbeta)
        self.beta.grad = np.sum(upstream_gradient, axis=0)

        # 2. Gradient of the loss with respect to gamma (dL/dgamma)
        self.gamma.grad = np.sum(upstream_gradient * x_normalized, axis=0)
        
        # --- Calculate Gradient to Pass Downstream (dL/dX) ---

        # 3. Gradient of the loss with respect to the normalized input (dL/dx_normalized)
        d_x_normalized = upstream_gradient * self.gamma.data

        # 4. Backpropagate through the normalization step
        # Gradient of the loss with respect to the (biased) variance
        d_var = np.sum(d_x_normalized * x_centered * -0.5 * (std_inv**3), axis=0) # [D]
        
        # 5. x_centered
        d_x_centered1 = d_x_normalized * std_inv
        d_x_centered2 = d_var * 2 * x_centered / N
        d_x_centered = d_x_centered1 + d_x_centered2
        d_mean = -1 * np.sum(d_x_centered, axis=0) # [D]
        
        # 6. x 
        downstream_gradient = d_mean / N + d_x_centered
        
        return downstream_gradient

class BatchNorm2d(Module):
    """
    Implements Batch Normalization for a 4D input of shape (N, C, H, W).

    This layer normalizes its inputs to have a mean of 0 and a variance of 1
    over the batch dimension. It then scales and shifts the result using
    learnable parameters, gamma and beta. This implementation matches PyTorch's
    behavior regarding biased/unbiased variance.
    """
    def __init__(
        self, 
        num_features: int,
        momentum: float = 0.1,
        eps: float = 1e-5,
    ):
        super().__init__()
        self.momentum = momentum
        self.eps = eps
        self.num_features = num_features # D
        
        # Learning parameters
        self.gamma = Parameter(np.ones(num_features, dtype=np.float32))
        self.beta = Parameter(np.zeros(num_features, dtype=np.float32))
        
        # Non parameter states
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var = np.ones(num_features, dtype=np.float32)

    def forward(self, X: np.ndarray):
        """
        Performs the forward pass for Batch Normalization.

        The behavior differs between training and evaluation modes.
        - In training mode, it uses the current batch's mean and variance.
        - In evaluation mode, it uses the stored running mean and variance.
        """
        if X.ndim != 4 or X.shape[1] != self.num_features:
            raise ValueError(f"Input must be [N, {self.num_features}] shape")
        
        # Input X has shape [N, C, H, W]
        N, C, H, W = X.shape
        
        if self._train:
            # --- Training Mode ---
            # 1. Calculate the mean and BIASED variance of the current batch
            batch_mean = np.mean(X, axis=(0, 2, 3), keepdims=True)
            batch_var = np.var(X, axis=(0, 2, 3), keepdims=True, ddof=0) # population variance
            
            # 2. Normalize the batch
            x_centered = X - batch_mean
            std_inv = 1.0 / np.sqrt(batch_var + self.eps)
            x_normalized = x_centered * std_inv
            
            # 3. Update the running mean and variance using momentum
            self.running_mean = (1 - self.momentum) * self.running_mean + self.momentum * np.squeeze(batch_mean)
            
            # 4. Update running variance using the UNBIASED variance estimate
            # This is the key change to match PyTorch.
            if N > 1:
                # ddof=1 divides by N-1, giving the unbiased sample variance.
                batch_var_unbiased = np.var(X, axis=(0, 2, 3), keepdims=True, ddof=1) # sample variance
                self.running_var = (1 - self.momentum) * self.running_var + self.momentum * np.squeeze(batch_var_unbiased)
            # If N=1, variance is 0, and we don't update running_var.

            # 4. Cache necessary values for the backward pass
            # The backward pass depends on the biased variance used for normalization.
            self.cache['x_normalized'] = x_normalized
            self.cache['x_centered'] = x_centered
            self.cache['std_inv'] = std_inv
        
        else:
            # --- Evaluation Mode ---
            # Reshape running stats from (C,) to (1, C, 1, 1) for broadcasting
            running_mean_reshaped = self.running_mean.reshape(1, C, 1, 1)
            running_var_reshaped = self.running_var.reshape(1, C, 1, 1)
            
            # Use the stored running statistics for normalization
            x_centered = X - running_mean_reshaped
            std_inv = 1.0 / np.sqrt(running_var_reshaped + self.eps)
            x_normalized = x_centered * std_inv
            
        # 5. Scale and shift the normalized output
        # This happens in both training and evaluation modes
        gamma_reshaped = self.gamma.data.reshape(1, C, 1, 1)
        beta_reshaped = self.beta.data.reshape(1, C, 1, 1)
        
        output = gamma_reshaped * x_normalized + beta_reshaped
        return output
    
    def backward(self, upstream_gradient: np.ndarray):
        """
        Performs the backward pass for Batch Normalization.
        The backward pass logic does not change, as it's derived from the
        normalization step, which still uses the biased variance.
        """
        # Upstream gradient has shape [N, C, H, W]
        N, C, H, W = upstream_gradient.shape
        num_elements = N * H * W
        
        # Retrieve cached values from the forward pass
        x_normalized = self.cache['x_normalized']
        x_centered = self.cache['x_centered']
        std_inv = self.cache['std_inv']
        
        # --- Calculate Gradients for Learnable Parameters (gamma and beta) ---

        # 1. Gradient of the loss with respect to beta (dL/dbeta)
        self.beta.grad = np.sum(upstream_gradient, axis=(0, 2, 3))

        # 2. Gradient of the loss with respect to gamma (dL/dgamma)
        self.gamma.grad = np.sum(upstream_gradient * x_normalized, axis=(0, 2, 3))
        
        # --- Calculate Gradient to Pass Downstream (dL/dX) ---

        # 3. Gradient of the loss with respect to the normalized input (dL/dx_normalized)
        gamma_reshaped = self.gamma.data.reshape(1, C, 1, 1)
        d_x_normalized = upstream_gradient * gamma_reshaped

        # 4. Backpropagate through the normalization step
        # Gradient of the loss with respect to the (biased) variance
        d_var = np.sum(d_x_normalized * x_centered * -0.5 * (std_inv**3), axis=(0, 2, 3), keepdims=True) # [D]
        
        # 5. Gradient w.r.t. mean        
        d_x_centered1 = d_x_normalized * std_inv
        d_x_centered2 = d_var * 2 * x_centered / num_elements
        d_x_centered = d_x_centered1 + d_x_centered2
        d_mean = -1 * np.sum(d_x_centered, axis=(0, 2, 3), keepdims=True) # [D]
        
        # 6. x 
        downstream_gradient = d_mean / num_elements + d_x_centered
        
        return downstream_gradient
    

"""
Loss Function
"""

class SoftmaxCrossEntropyLoss(Module):
    def __init__(self):
        super().__init__()
    
    def forward(self, logits: np.ndarray, labels: np.ndarray):
        # logits [N, C]
        N = logits.shape[0] # batch size

        # Subtract max
        logits_shifted = logits - np.max(logits, axis=1, keepdims=True)

        # Softmax
        exp_logits = np.exp(logits_shifted)
        probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
        
        # Cross entropy loss
        true_class_probs = probs[np.arange(N), labels]
        true_class_probs = np.maximum(true_class_probs, 1e-15)
        
        # Log likelihood
        log_likelihood = -np.log(true_class_probs)
        
        # Average loss over the batch
        loss = np.sum(log_likelihood) / N

        # Cache values
        self.cache['probs'] = probs
        self.cache['labels'] = labels
        self.cache['N'] = N

        return loss
        
    def backward(self):
        # Load cache
        probs = self.cache['probs']
        labels = self.cache['labels']
        N = self.cache['N']
        
        # Gradient
        y_onehot = np.zeros_like(probs)
        y_onehot[np.arange(N), labels] = 1
        d_logits = probs - y_onehot
        
        # We want to minimise average loss, not the total loss
        d_logits /= N
        
        return d_logits        

"""
Optimisers
"""

class Optimiser:
    def __init__(self, model: Module, learning_rate: float):
        self.model = model
        self.learning_rate = learning_rate
        
    def step(self):
        raise NotImplementedError
    
    def zero_grad(self):
        """A convenience method to clear the gradients of the model."""
        for p in self.model.parameters():
            p.grad.fill(0)

class SGD(Optimiser):
    def __init__(
        self, 
        model: Module, 
        learning_rate: float,
        weight_decay: float = 0.0,
    ):
        super().__init__(model, learning_rate)
        self.weight_decay = weight_decay

    def step(self):
        for p in self.model.parameters():
            # The gradient of the loss function
            loss_grad = p.grad
            
            # Combine loss gradient with weight decay (L2 regularization)
            # The full gradient for the update is (dL/dW + lambda*W)
            # This is applied only to weight tensors, not biases.
            if self.weight_decay > 0 and p.data.ndim > 1:
                # Calculate the final gradient used for the update
                # This avoids modifying p.grad or a copy of it.
                total_grad = loss_grad + self.weight_decay * p.data
            else:
                # For biases or if weight_decay is zero
                total_grad = loss_grad

            # Update the parameter's data in-place
            p.data -= self.learning_rate * total_grad


class RMSProp(Optimiser):
    def __init__(
        self,
        model: Module,
        learning_rate: float,
        alpha: float = 0.99,
        epsilon: float = 1e-8,
        weight_decay: float = 0.0,
    ):
        super().__init__(model, learning_rate)
        self.alpha = alpha  # Decay rate for the moving average
        self.epsilon = epsilon
        self.weight_decay = weight_decay

        # State for storing the moving average of squared gradients
        self.s_states = [np.zeros_like(p.data) for p in self.model.parameters()]

    def step(self):
        zipped_parameters = zip(self.model.parameters(), self.s_states)

        for p, s in zipped_parameters:
            loss_grad = p.grad

            # 1. Decoupled Weight Decay
            # Applied directly to the weights, similar to AdamW.
            # This is only done for weight tensors (ndim > 1).
            if self.weight_decay > 0 and p.data.ndim > 1:
                p.data *= (1.0 - self.learning_rate * self.weight_decay)

            # 2. Update the moving average of squared gradients
            # s_t = alpha * s_{t-1} + (1 - alpha) * g_t^2
            s *= self.alpha
            s += (1 - self.alpha) * (loss_grad ** 2)

            # 3. Update the parameter
            # The division by sqrt(s_t) adapts the learning rate.
            # theta_t = theta_{t-1} - lr * g_t / (sqrt(s_t) + eps)
            update_vector = self.learning_rate * loss_grad / (np.sqrt(s) + self.epsilon)
            p.data -= update_vector


class AdamW(Optimiser):
    def __init__(
        self,
        model: Module,
        learning_rate: float,
        weight_decay: float = 0.0,
        beta1: float = 0.9,
        beta2: float = 0.999,
        epsilon: float = 1e-8,
    ):
        super().__init__(model, learning_rate)
        self.weight_decay = weight_decay
        self.beta1 = beta1
        self.beta2 = beta2
        self.epsilon = epsilon

        self.m_states = []
        self.v_states = [] 
        for p in self.model.parameters():
            self.m_states.append(np.zeros_like(p.data))
            self.v_states.append(np.zeros_like(p.data))
        
        self.t = 0
        
    def step(self):
        self.t += 1
        zipped_parameters = zip(
            self.model.parameters(),
            self.m_states,
            self.v_states
        )
        
        for p, m, v in zipped_parameters:
            # The gradient of the loss function
            loss_grad = p.grad
            
            # 1. Update biased first moment estimate (momentum)
            # m_t = beta1 * m_{t-1} + (1 - beta1) * g_t
            m *= self.beta1
            m += (1 - self.beta1) * loss_grad

            # 2. Update biased second moment estimate (adaptive term)
            # v_t = beta2 * v_{t-1} + (1 - beta2) * g_t^2
            v *= self.beta2
            v += (1 - self.beta2) * (loss_grad ** 2)
            
            # 3. Compute bias-corrected moment estimates
            # These corrections help during the initial steps of training
            m_hat = m / (1 - self.beta1 ** self.t)
            v_hat = v / (1 - self.beta2 ** self.t)
            
            # 4. AdamW-style Decoupled Weight Decay
            # Instead of adding the decay to the gradient, we apply it
            # directly to the weights. This is only done for weight tensors.
            if self.weight_decay > 0 and p.data.ndim > 1:
                p.data *= (1.0 - self.learning_rate * self.weight_decay)
            
            # 5. Update the parameter
            # theta_t = theta_{t-1} - lr * m_hat / (sqrt(v_hat) + eps)
            update_vector = self.learning_rate * m_hat / (np.sqrt(v_hat) + self.epsilon)
            p.data -= update_vector


"""
Data Utilities
"""
class DataLoader:
    """
    A simple DataLoader to iterate over datasets in mini-batches.
    """
    def __init__(self, x: np.ndarray, y: np.ndarray, batch_size: int = 32, shuffle: bool = True):
        self.x = x
        self.y = y
        self.batch_size = batch_size
        self.shuffle = shuffle
        self.n_samples = self.x.shape[0]
        self.n_batches = int(np.ceil(self.n_samples / self.batch_size))

    def __iter__(self):
        """
        Creates an iterator that yields batches of data. If shuffle is True,
        the data is shuffled at the beginning of each epoch (iteration).
        """
        indices = np.arange(self.n_samples)
        if self.shuffle:
            np.random.shuffle(indices)

        for i in range(0, self.n_batches):
            start_idx = i * self.batch_size
            end_idx = (i + 1) * self.batch_size
            batch_indices = indices[start_idx:end_idx]
            yield self.x[batch_indices], self.y[batch_indices]

    def __len__(self):
        """Returns the number of batches in the dataloader."""
        return self.n_batches

"""
Train script
"""

def train_loop(
    train_loader: DataLoader,
    optimizer: Optimiser,
    loss_fnc: Module,
    num_epochs: int,
    val_loader: DataLoader | None = None,
    print_every_n: int = 100,
):
    """A generic training loop."""
    print("Starting training...")
    
    loss_history = []
    train_acc_history = []
    val_acc_history = []
    
    val_accuracy = test_loop_classification(optimizer.model, val_loader)
    print(f"Epoch {0:03d}: Avg. Val Accuracy = {val_accuracy:.4f}")
    
    for epoch in tqdm.tqdm(range(num_epochs)):
        # Set model to training mode (e.g., for dropout or batchnorm later)
        optimizer.model.train()
        epoch_loss = 0.0
        
        # Wrap the dataloader with tqdm for a progress bar
        # progress_bar = tqdm.tqdm(data_loader, desc=f"Epoch {epoch+1}/{num_epochs}", leave=False)
        
        for i, (x_batch, y_batch) in enumerate(train_loader):
            # 1. Clear old gradients from previous steps
            optimizer.zero_grad()

            # 2. Forward pass: compute predicted y by passing x to the model
            y_pred = optimizer.model(x_batch) # Using the __call__ method

            # 3. Compute loss
            loss = loss_fnc(y_pred, y_batch)
            loss_history.append(loss)
            
            # 4. Backward pass: compute gradient of the loss with respect to model parameters
            grad = loss_fnc.backward()
            optimizer.model.backward(grad)

            # 5. Calling the step function on an Optimizer to update its parameters
            optimizer.step()
            
            epoch_loss += loss

            if i % print_every_n == 0:
                print(f"epoch {epoch+1} batch {i} loss {loss}")
            
        # Calculate and print the average loss for the epoch
        epoch_summary = f"Epoch {epoch+1:03d}: "
        avg_epoch_loss = epoch_loss / len(train_loader)
        epoch_summary += f"Avg. Train Loss = {avg_epoch_loss:.4f} "
        
        train_accuracy = test_loop_classification(optimizer.model, train_loader)
        train_acc_history.append(train_accuracy)
        epoch_summary += f"Train Accuracy = {train_accuracy:.4f} "

        if val_loader is not None:
            val_accuracy = test_loop_classification(optimizer.model, val_loader)
            val_acc_history.append(val_accuracy)
            epoch_summary += f"Val Accuracy = {val_accuracy:.4f} "

        print(epoch_summary)

    print("Training complete")
    return loss_history, train_acc_history, val_acc_history
    
def test_loop_classification(
    model: Module,
    data_loader: DataLoader,
):
    """A generic training loop."""
    model.eval()
    num_correct_predictions = 0
    num_total_predictions = data_loader.n_samples
    
    for x_batch, y_batch in data_loader:
        test_logits = model(x_batch)
        test_predictions = np.argmax(test_logits, axis=1)
        num_correct_predictions += np.sum(test_predictions == y_batch)
        
    accuracy  = num_correct_predictions / num_total_predictions
    return accuracy
