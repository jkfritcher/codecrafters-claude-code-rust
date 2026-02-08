use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde_json::{Value, json};
use std::{env, process};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();

    let base_url = env::var("OPENROUTER_BASE_URL")
        .unwrap_or_else(|_| "https://openrouter.ai/api/v1".to_string());

    let api_key = env::var("OPENROUTER_API_KEY").unwrap_or_else(|_| {
        eprintln!("OPENROUTER_API_KEY is not set");
        process::exit(1);
    });

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    #[allow(unused_variables)]
    let response: Value = client
        .chat()
        .create_byot(json!({
            "messages": [
                {
                    "role": "user",
                    "content": args.prompt
                }
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "ReadFile",
                        "description": "Reads the contents of the named file",
                        "parameters": {
                            "type": "object",
                            "properties": {
                                "file_name": {
                                    "type": "string",
                                    "description": "Name of the file to read the contents of"
                                }
                            }
                        }
                    },
                    "required": ["file_name"]
                }
            ],
            "model": "anthropic/claude-haiku-4.5",
        }))
        .await?;

    let choice = &response["choices"][0];

    // Show response message
    if let Some(content) = choice["message"]["content"].as_str() {
        if !content.is_empty() {
            println!("{}", content);
        }
    }

    // Process any tool calls
    if let Some(tool_calls) = choice["message"]["tool_calls"].as_array() {
        for tool_call in tool_calls {
            let func = &tool_call["function"];
            let func_name = func["name"].as_str().ok_or("Failed to get func_name")?;
            let func_arguments: Value = {
                let args = func["arguments"].as_str().ok_or("Failed to get func_arguments")?;
                serde_json::from_str(args)?
            };
            match func_name {
                "ReadFile" => {
                    read_file(func_arguments["file_name"].as_str().ok_or("Failed to get file_name")?)?;
                },
                _ => eprintln!("Unexpected func_name ({})", func_name.to_string() )
            }
        }
    }

    Ok(())
}

fn read_file(file_name: &str) -> Result<(), std::io::Error> {
    let data = std::fs::read_to_string(file_name)?;
    print!("{}", data);
    return Ok(())
}
