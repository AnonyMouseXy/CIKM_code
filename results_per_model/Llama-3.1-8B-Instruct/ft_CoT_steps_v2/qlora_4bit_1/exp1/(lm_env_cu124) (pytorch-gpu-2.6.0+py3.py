(lm_env_cu124) (pytorch-gpu-2.6.0+py3.12.8) bash-5.1$ python generate_from_model_greedy_batched.py --modeldir $MODELPATH/model --outputdir $MODELPATH/evaluation/model --dataset $DATASETDIR --maxsamples 64 --batchsize 32 --quantized 4bit
`low_cpu_mem_usage` was None, now default to True since model is quantized.
Loading checkpoint shards: 100%|██████████████████████████████████████████| 4/4 [00:05<00:00,  1.44s/it]
generating for ../results_per_model/Llama-3.1-8B-Instruct/datasets_formatted/CoT/steps_v2/train_CoT_steps_v2.json
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 7126 entries, 0 to 7125
Data columns (total 8 columns):
 #   Column                     Non-Null Count  Dtype 
---  ------                     --------------  ----- 
 0   input                      7126 non-null   object
 1   output                     7126 non-null   object
 2   system_prompt              7126 non-null   object
 3   source_id                  7126 non-null   int64 
 4   formatted_question         7126 non-null   object
 5   input_ids                  7126 non-null   object
 6   groundtruth_output_tokens  7126 non-null   object
 7   groundtruth_len            7126 non-null   int64 
dtypes: int64(2), object(6)
memory usage: 445.5+ KB
None
/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/transformers/generation/configuration_utils.py:628: UserWarning: `do_sample` is set to `False`. However, `temperature` is set to `0.6` -- this flag is only used in sample-based generation modes. You should set `do_sample=True` or unset `temperature`.
  warnings.warn(
/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/transformers/generation/configuration_utils.py:633: UserWarning: `do_sample` is set to `False`. However, `top_p` is set to `0.9` -- this flag is only used in sample-based generation modes. You should set `do_sample=True` or unset `top_p`.
  warnings.warn(
Setting `pad_token_id` to `eos_token_id`:128001 for open-end generation.
The 'batch_size' attribute of StaticCache is deprecated and will be removed in v4.49. Use the more precisely named 'self.max_batch_size' attribute instead.
Using `torch.compile`.
Traceback (most recent call last):
  File "/lustre/fswork/projects/rech/nmt/uqv98zv/CausallyReasoningLLMs/evaluation/generate_from_model_greedy_batched.py", line 109, in <module>
    generate(model, tokenizer, os.path.join(args.dataset, f), os.path.join(args.outputdir, f), args.maxnewtokens, args.maxsamples, args.margintokens, args.batchsize)
  File "/lustre/fswork/projects/rech/nmt/uqv98zv/CausallyReasoningLLMs/evaluation/generate_from_model_greedy_batched.py", line 76, in generate
    df["greedy_for_accuracy"] = pd.Series(generate_all_dataset(dataloader, model, greedy_config, margintokens, "input_ids", "attention_mask", "groundtruth_len"))
                                          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fswork/projects/rech/nmt/uqv98zv/CausallyReasoningLLMs/evaluation/generate_from_model_greedy_batched.py", line 47, in generate_all_dataset
    res = infer_on_model_greedy_batched(input_ids, model, generation_config, max_new_tokens)
          ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fswork/projects/rech/nmt/uqv98zv/CausallyReasoningLLMs/evaluation/generate_from_model_greedy_batched.py", line 20, in infer_on_model_greedy_batched
    output = model.generate(input_ids, attention_mask=torch.ones(input_ids.shape, dtype=int).to(model.device),  **generation_config, return_dict_in_generate=True, output_scores=True, max_new_tokens=max_new_tokens)
             ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/utils/_contextlib.py", line 116, in decorate_context
    return func(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/transformers/generation/utils.py", line 2255, in generate
    result = self._sample(
             ^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/transformers/generation/utils.py", line 3257, in _sample
    outputs = model_forward(**model_inputs, return_dict=True)
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/eval_frame.py", line 574, in _fn
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1739, in _wrapped_call_impl
    return self._call_impl(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/nn/modules/module.py", line 1750, in _call_impl
    return forward_call(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 1380, in __call__
    return self._torchdynamo_orig_callable(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 547, in __call__
    return _compile(
           ^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 986, in _compile
    guarded_code = compile_inner(code, one_graph, hooks, transform)
                   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 715, in compile_inner
    return _compile_inner(code, one_graph, hooks, transform)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_utils_internal.py", line 95, in wrapper_function
    return function(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 750, in _compile_inner
    out_code = transform_code_object(code, transform)
               ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/bytecode_transformation.py", line 1361, in transform_code_object
    transformations(instructions, code_options)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 231, in _fn
    return fn(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/convert_frame.py", line 662, in transform
    tracer.run()
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 2868, in run
    super().run()
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1052, in run
    while self.step():
          ^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 962, in step
    self.dispatch_table[inst.opcode](self, inst)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 659, in wrapper
    return inner_fn(self, inst)
           ^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1736, in CALL_FUNCTION_EX
    self.call_function(fn, argsvars.items, kwargsvars)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 897, in call_function
    self.push(fn.call_function(self, args, kwargs))  # type: ignore[arg-type]
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/lazy.py", line 170, in realize_and_forward
    return getattr(self.realize(), name)(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/nn_module.py", line 914, in call_function
    return variables.UserFunctionVariable(fn, source=source).call_function(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 317, in call_function
    return super().call_function(tx, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 118, in call_function
    return tx.inline_user_function_return(self, [*self.self_args(), *args], kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 903, in inline_user_function_return
    return InliningInstructionTranslator.inline_call(self, fn, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3072, in inline_call
    return cls.inline_call_(parent, func, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3198, in inline_call_
    tracer.run()
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1052, in run
    while self.step():
          ^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 962, in step
    self.dispatch_table[inst.opcode](self, inst)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 659, in wrapper
    return inner_fn(self, inst)
           ^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1736, in CALL_FUNCTION_EX
    self.call_function(fn, argsvars.items, kwargsvars)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 897, in call_function
    self.push(fn.call_function(self, args, kwargs))  # type: ignore[arg-type]
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/nn_module.py", line 914, in call_function
    return variables.UserFunctionVariable(fn, source=source).call_function(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 317, in call_function
    return super().call_function(tx, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 118, in call_function
    return tx.inline_user_function_return(self, [*self.self_args(), *args], kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 903, in inline_user_function_return
    return InliningInstructionTranslator.inline_call(self, fn, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3072, in inline_call
    return cls.inline_call_(parent, func, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3198, in inline_call_
    tracer.run()
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1052, in run
    while self.step():
          ^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 962, in step
    self.dispatch_table[inst.opcode](self, inst)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 659, in wrapper
    return inner_fn(self, inst)
           ^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1736, in CALL_FUNCTION_EX
    self.call_function(fn, argsvars.items, kwargsvars)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 897, in call_function
    self.push(fn.call_function(self, args, kwargs))  # type: ignore[arg-type]
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/lazy.py", line 170, in realize_and_forward
    return getattr(self.realize(), name)(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/nn_module.py", line 914, in call_function
    return variables.UserFunctionVariable(fn, source=source).call_function(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 317, in call_function
    return super().call_function(tx, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 118, in call_function
    return tx.inline_user_function_return(self, [*self.self_args(), *args], kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 903, in inline_user_function_return
    return InliningInstructionTranslator.inline_call(self, fn, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3072, in inline_call
    return cls.inline_call_(parent, func, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3198, in inline_call_
    tracer.run()
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1052, in run
    while self.step():
          ^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 962, in step
    self.dispatch_table[inst.opcode](self, inst)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 659, in wrapper
    return inner_fn(self, inst)
           ^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 2341, in CALL
    self._call(inst)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 2335, in _call
    self.call_function(fn, args, kwargs)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 897, in call_function
    self.push(fn.call_function(self, args, kwargs))  # type: ignore[arg-type]
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/lazy.py", line 170, in realize_and_forward
    return getattr(self.realize(), name)(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/nn_module.py", line 914, in call_function
    return variables.UserFunctionVariable(fn, source=source).call_function(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 317, in call_function
    return super().call_function(tx, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 118, in call_function
    return tx.inline_user_function_return(self, [*self.self_args(), *args], kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 903, in inline_user_function_return
    return InliningInstructionTranslator.inline_call(self, fn, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3072, in inline_call
    return cls.inline_call_(parent, func, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3198, in inline_call_
    tracer.run()
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1052, in run
    while self.step():
          ^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 962, in step
    self.dispatch_table[inst.opcode](self, inst)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 659, in wrapper
    return inner_fn(self, inst)
           ^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1736, in CALL_FUNCTION_EX
    self.call_function(fn, argsvars.items, kwargsvars)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 897, in call_function
    self.push(fn.call_function(self, args, kwargs))  # type: ignore[arg-type]
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/lazy.py", line 170, in realize_and_forward
    return getattr(self.realize(), name)(*args, **kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/nn_module.py", line 914, in call_function
    return variables.UserFunctionVariable(fn, source=source).call_function(
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 317, in call_function
    return super().call_function(tx, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/functions.py", line 118, in call_function
    return tx.inline_user_function_return(self, [*self.self_args(), *args], kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 903, in inline_user_function_return
    return InliningInstructionTranslator.inline_call(self, fn, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3072, in inline_call
    return cls.inline_call_(parent, func, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 3198, in inline_call_
    tracer.run()
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 1052, in run
    while self.step():
          ^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 962, in step
    self.dispatch_table[inst.opcode](self, inst)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 659, in wrapper
    return inner_fn(self, inst)
           ^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 2341, in CALL
    self._call(inst)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 2335, in _call
    self.call_function(fn, args, kwargs)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/symbolic_convert.py", line 897, in call_function
    self.push(fn.call_function(self, args, kwargs))  # type: ignore[arg-type]
              ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/misc.py", line 1022, in call_function
    return self.obj.call_method(tx, self.name, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/user_defined.py", line 823, in call_method
    return super().call_method(tx, name, args, kwargs)
           ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/variables/base.py", line 414, in call_method
    unimplemented(f"call_method {self} {name} {args} {kwargs}")
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/torch/_dynamo/exc.py", line 317, in unimplemented
    raise Unsupported(msg, case_name=case_name)
torch._dynamo.exc.Unsupported: call_method UserDefinedObjectVariable(Params4bit) t [] {}

from user code:
   File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/transformers/models/llama/modeling_llama.py", line 831, in forward
    outputs = self.model(
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/transformers/models/llama/modeling_llama.py", line 589, in forward
    layer_outputs = decoder_layer(
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/transformers/models/llama/modeling_llama.py", line 332, in forward
    hidden_states, self_attn_weights = self.self_attn(
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/transformers/models/llama/modeling_llama.py", line 266, in forward
    query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/peft/tuners/lora/bnb.py", line 496, in forward
    result = self.base_layer(x, *args, **kwargs)
  File "/lustre/fshomisc/sup/pub/miniforge/24.9.0/envs/pytorch-gpu-2.6.0+py3.12.8/lib/python3.12/site-packages/bitsandbytes/nn/modules.py", line 484, in forward
    return bnb.matmul_4bit(x, self.weight.t(), bias=bias, quant_state=self.weight.quant_state).to(inp_dtype)

Set TORCH_LOGS="+dynamo" and TORCHDYNAMO_VERBOSE=1 for more information


You can suppress this exception and fall back to eager by setting:
    import torch._dynamo
    torch._dynamo.config.suppress_errors = True
