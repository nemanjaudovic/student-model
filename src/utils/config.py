import functools
import hydra

from typing import Any, Callable, Dict

def process_path(path: str) -> str:
    if "--" in path:
        name_or_path, target_obj = path.split("--") 
        target_path = name_or_path + '.' + target_obj
    target_path = target_path.replace('/', '.')
    return target_path
    

def auto_map(target: str, *args, partial=True, wrap=None, **kwargs) -> Callable[... , Any]:
    # Process target path so it is suitable for hydra
    target_path = process_path(target)

    # Get class reference -> func
    func = hydra.utils.get_method(path=target_path) # func is class reference, constructor for object still needs to be called

    # Wrap object with a function or something else
    if wrap is not None:
        func = wrap(func)

    # Init object
    obj = functools.partial(func, *args, **kwargs) # This is functools.partial object, it is Callable that knows which function(func) with which args will it call

    if partial:
        return obj # This is functools.partial object, Callable
    else:
        return obj()


def instantiate(registry: Dict[str, str], config, *args, partial=True, wrap=None, **kwargs) -> Callable[..., Any]:
    # Get dataset class path suitable for hydra
    _name_ = config.pop('_name_')
    _target_ = registry[_name_]

    # Get class reference
    func = hydra.utils.get_method(_target_)

    # Wrap
    if wrap is not None:
        func = wrap(func)

    # Get partial object
    obj = functools.partial(func, *args, **config, **kwargs)

    # Restore the name
    if _name_ is not None:
        config["_name_"] = _name_

    # return 
    if partial:
        return obj
    else:
        return obj()
    





    

