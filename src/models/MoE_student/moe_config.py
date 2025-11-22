from dataclasses import asdict, dataclass
from typing import Optional
from transformers import PretrainedConfig

from transformers import logging


logger = logging.get_logger(__name__)


class TransformerLayerConfig(PretrainedConfig):
    def __init__(
        self,
        hidden_size=512,
        num_attention_heads=16,
        intermediate_size=2048,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=2050,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        position_embedding_type="absolute",
        use_cache=True,
        emb_layer_norm_before=None,
        token_dropout=False,
        add_bias_fnn=True,
        loss_weights=None,
        repeat_embed=False,
        is_decoder=False,
        **kwargs,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.position_embedding_type = position_embedding_type
        self.use_cache = use_cache
        self.emb_layer_norm_before = emb_layer_norm_before
        self.token_dropout = token_dropout
        self.add_bias_fnn = add_bias_fnn
        self.loss_weights = loss_weights
        self.repeat_embed = repeat_embed
        self.is_decoder = is_decoder


class LstmLayerConfig(PretrainedConfig):
    def __init__(
            self,
            hidden_size=512,
            numb_lstm=1,
            dropout=0.0
            ):
        super().__init__()
        self.hidden_size = hidden_size
        self.numb_lstm = numb_lstm
        self.dropout = dropout


class CnnLayerConfig(PretrainedConfig):
    def __init__(
            self,
            hidden_size=512,
            kernel_size=3,
            numb_conv=1,
            dropout=0.0

    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.kernel_size = kernel_size
        self.numb_conv = numb_conv
        self.dropout = dropout


class HyenaLayerConfig(PretrainedConfig):
    def __init__(self,
                 hidden_size=512,
                 l_max=32770,
                 hyena_order=2,
                 hyena_dropout=0.0,
                 filter_dropout=0.0,
                 short_filter_order=3,
                 use_bias=True,
                 hyena_filter_dropout=0.0,
                 filter_order=64,
                 activation_freq=10,
                 emb_dim=5,
                 embed_dropout=0.1,
                 train_freq=True,
                 num_inner_mlps= 2):
        super().__init__()

        self.d_model = hidden_size
        self.max_seq_len = l_max
        self.hyena_order= hyena_order
        self.hyena_dropout= hyena_dropout
        self.filter_dropout = filter_dropout
        self.short_filter_order = short_filter_order

        self.use_bias = use_bias
        self.hyena_filter_dropout = hyena_filter_dropout
        self.filter_order = filter_order
        self.activation_freq = activation_freq
        self.emb_dim = emb_dim
        self.embed_dropout = embed_dropout
        self.train_freq = train_freq
        self.num_inner_mlps = num_inner_mlps


class MambaLayerConfig(PretrainedConfig):
    def __init__(self,
            d_input = 512, # Dimension of each vector in the input sequence (i.e. token size)
            d_model = 384,      # Dimension of the visible state space
            d_state = 384,      # Dimension of the latent hidden states
            d_discr = 128,      # Rank of the discretization matrix Δ
            ker_size = 10,      # Kernel size of the convolution in the MambaBlock
            parallel = False,  # Whether to use the sequential or the parallel implementation
        ):
        self.d_input = d_input
        self.d_model = d_model
        self.d_state = d_state
        self.d_discr = d_discr
        self.ker_size = ker_size
        self.parallel = parallel
        



class EmbeddingAttConfig(PretrainedConfig):
    def __init__(
        self,
        hidden_size=512,
        num_attention_heads=16,
        intermediate_size=2048,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
        max_position_embeddings=2050,
        initializer_range=0.02,
        layer_norm_eps=1e-12,
        position_embedding_type="absolute",
        use_cache=True,
        emb_layer_norm_before=None,
        token_dropout=False,
        add_bias_fnn=True,
        loss_weights=None,
        repeat_embed=False,
        is_decoder=False,
        **kwargs,
    ):
        super().__init__()

        self.hidden_size = hidden_size
        self.num_attention_heads = num_attention_heads
        self.intermediate_size = intermediate_size
        self.hidden_dropout_prob = hidden_dropout_prob
        self.attention_probs_dropout_prob = attention_probs_dropout_prob
        self.max_position_embeddings = max_position_embeddings
        self.initializer_range = initializer_range
        self.layer_norm_eps = layer_norm_eps
        self.position_embedding_type = position_embedding_type
        self.use_cache = use_cache
        self.emb_layer_norm_before = emb_layer_norm_before
        self.token_dropout = token_dropout
        self.add_bias_fnn = add_bias_fnn
        self.loss_weights = loss_weights
        self.repeat_embed = repeat_embed
        self.is_decoder = is_decoder


class MoEStudentConfig(PretrainedConfig):
    def __init__(
        self,
        vocab_size=None,
        mask_token_id=None,
        pad_token_id=None,
        num_layers=6,
        hidden_size=512,
        intermediate_size = 2048,
        embedding_att_config: EmbeddingAttConfig=EmbeddingAttConfig(),
        transformer_layer_config: TransformerLayerConfig=TransformerLayerConfig(),
        lstm_layer_config: LstmLayerConfig=LstmLayerConfig(),
        cnn_layer_config: CnnLayerConfig=CnnLayerConfig(),
        hyena_layer_config: HyenaLayerConfig=HyenaLayerConfig(),
        mamba_layer_config: MambaLayerConfig=MambaLayerConfig(),
        **kwargs,
    ):
        super().__init__(
            **kwargs
        )
        self.mask_token_id = mask_token_id
        self.pad_token_id = pad_token_id
        self.vocab_size = vocab_size
        self.transformer_layer_config = transformer_layer_config
        self.lstm_layer_config = lstm_layer_config
        self.cnn_layer_config = cnn_layer_config
        self.hyena_layer_config = hyena_layer_config
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_layers = num_layers
        self.embedding_att_config = embedding_att_config
        self.mamba_layer_config = mamba_layer_config

        if TransformerLayerConfig is not None:
            if hidden_size != transformer_layer_config.hidden_size:
                raise ValueError("Hidden sizes missmatch for transformer layer")
        if LstmLayerConfig is not None:
            if hidden_size != lstm_layer_config.hidden_size:
                raise ValueError("Hidden sizes missmatch for lstm layer")
        if CnnLayerConfig is not None:
            if hidden_size != cnn_layer_config.hidden_size:
                raise ValueError("Hidden sizes missmatch for cnn layer")
        if HyenaLayerConfig is not None:
            if hidden_size != hyena_layer_config.d_model:
                raise ValueError("Hidden sizes missmatch for hyena layer")