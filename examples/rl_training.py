#!/usr/bin/env python3
"""A complete example of how to configure and run the RL training pipeline
programmatically.
"""

import json
import logging
import sys
from pathlib import Path

from transformers import AutoTokenizer

from backtracking_llm.rl.config import (RLConfig, EnvConfig, TrainingConfig,
                                        ShapingConfig)
from backtracking_llm.rl.data import TextFilePromptProvider
from backtracking_llm.rl.trainers import RLTrainer

# This is a simple example, so we'll catch broad exceptions.
# pylint: disable=broad-exception-caught

logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(levelname)s - %(message)s',
                    stream=sys.stdout)

MODEL_NAME = 'Qwen/Qwen2.5-0.5B-Instruct'


def create_dummy_prompts(file_path: Path) -> None:
    """Creates a dummy prompt file for the example."""
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    with open(file_path, 'w', encoding='utf-8') as f:
        for a, b in [(3, 4), (12, 30), (25, 17), (8, 9), (40, 2)]:
            messages = [{'role': 'user', 'content': f'What is {a} + {b}?'}]
            prompt = tokenizer.apply_chat_template(messages,
                                                   tokenize=False,
                                                   add_generation_prompt=True)
            f.write(json.dumps({'prompt': prompt, 'answer': a + b}) + '\n')
    logging.info('Created dummy prompt file at: %s', file_path)


def main() -> None:
    """Configures and runs an RL training session."""
    print('--- Backtracking LLM RL Training Example ---')
    print('This script will run a short RL training session:')
    print('1. Create a dummy prompts file.')
    print('2. Configure the PPO agent and environment.')
    print('3. Train for a few steps using a small model.')

    prompt_file = Path('example_prompts.jsonl')

    try:
        # 1. Setup Data
        if not prompt_file.exists():
            create_dummy_prompts(prompt_file)

        prompt_provider = TextFilePromptProvider(prompt_file, shuffle=True)

        # 2. Define Configuration
        # We use small values to make this example run quickly on CPU.
        config = RLConfig(
            model_name_or_path=MODEL_NAME,
            device='cpu',
            output_dir=Path('rl_example_output'),
            env=EnvConfig(max_backtrack=3, max_seq_length=64),
            training=TrainingConfig(
                total_timesteps=512,  # Very short run
                n_steps=128,
                batch_size=32,
                n_epochs=2),
            shaping=ShapingConfig(backtrack_action_penalty=0.05,
                                  repetition_penalty_weight=0.1))

        # 3. Initialize Trainer
        trainer = RLTrainer(config)

        # 4. Start Training
        print('\nStarting RL training... This may take a minute.')
        trainer.train(prompt_provider)

        print('\nRL training finished successfully!')
        print(f'Policy saved to: {config.output_dir}/policy.zip')

    except Exception as e:
        logging.error('The RL training example failed: %s', e, exc_info=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
