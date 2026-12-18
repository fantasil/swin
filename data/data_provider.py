
from fantasil_data.sources.hugging_face import load_from_huggingface
from fantasil_data.datasets import Cifar10,Cifar10AugentationConfig
from fantasil_data.adapter import Cifar10TorchAdapter,Cifar10FromTorch
from torch.utils.data import DataLoader

def build_CIFAR10_loader(mode,aug_config,batch_size,shuffle,drop_last,sample_per_class,size,**kwargs)->DataLoader:

    raw_dataset=load_from_huggingface(
        src="uoft-cs/cifar10",
        cache_dir="/data/cache"
    )


    # raw_dataset=load_from_huggingface(
    #         src="zalando-datasets/fashion_mnist",
    #         cache_dir="/data/cache"
    #     )



    cifar10=Cifar10(raw_dataset)
    dataset=cifar10.build_dataset(mode=mode,aug_config=aug_config,sample_per_class=sample_per_class,size=size)
    adapter=Cifar10TorchAdapter(dataset)

    dataloader=adapter.build_loader(
        batch_size=batch_size,
        shuffle=shuffle,
        drop_last=drop_last,
        **kwargs
    )

    return dataloader

def build_CIFAR10_loader_from_Torch(batch_size,drop_last,num_workers,train_per_class,valid_per_class=500,seed=42):
    root="/data/cifar10"
    cifar10=Cifar10FromTorch(root=root,num_class=10,train_per_class=train_per_class,valid_per_class=valid_per_class,seed=seed)
    return cifar10.build_cifar10_dataloader(batch_size=batch_size,drop_last=drop_last,num_workers=num_workers)