use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{env, process};

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'p', long)]
    prompt: String,
}

#[derive(Deserialize, Serialize)]
pub struct Request {
    messages: Vec<Value>,
    tools: Vec<Value>,
    model: String,
}

impl Request {
    pub fn new() -> Self {
        Self {
            messages: Vec::new(),
            tools: Vec::new(),
            model: String::from("anthropic/claude-haiku-4.5")
        }
    }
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

    // Initial request prompt
    let mut request = Request::new();
    request.messages.push(
        json!({
            "role": "user",
            "content": args.prompt
        })
    );

    // Tool set
    request.tools.push(
        json!({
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
        })
    );

    loop {
        #[allow(unused_variables)]
        let response: Value = client
            .chat()
            .create_byot(serde_json::to_value(&request)?)
            .await?;
        //eprintln!("response = {}", response);
        let choice = &response["choices"][0];

        let finish_reason = choice["finish_reason"].as_str().ok_or("Failed to get finish_reason")?;
        match finish_reason {
            "stop" => {
                // Show response message
                if let Some(content) = choice["message"]["content"].as_str() {
                    if !content.is_empty() {
                        println!("{}", content);
                    }
                }
                break;
            },
            "tool_calls" => {
                // Add tool_calls message to request struct
                let message = &choice["message"];
                request.messages.push(message.clone());

                // Process tool_calls requests
                let tool_calls = choice["message"]["tool_calls"].as_array().ok_or("Failed to retrieve tool_calls array")?;
                for tool_call in tool_calls {
                    let func = &tool_call["function"];
                    let func_name = func["name"].as_str().ok_or("Failed to get func_name")?;
                    let func_arguments: Value = {
                        let args = func["arguments"].as_str().ok_or("Failed to get func_arguments")?;
                        serde_json::from_str(args)?
                    };
                    match func_name {
                        "ReadFile" => {
                            let data = read_file(func_arguments["file_name"].as_str().ok_or("Failed to get file_name")?)?;
                            let tool_call_id = tool_call["id"].as_str().ok_or("Failed to retreieve tool_call_id")?;
                            request.messages.push(
                                json!({
                                    "role": "tool",
                                    "tool_call_id": tool_call_id,
                                    "content": &data
                                })
                            );
                        },
                        _ => eprintln!("Unexpected func_name ({})", func_name.to_string() )
                    }
                }
            },
            _ => { eprintln!("Unknown finish_reason ({})", finish_reason); }
        }
    }

    Ok(())
}

fn read_file(file_name: &str) -> Result<String, std::io::Error> {
    let data = std::fs::read_to_string(file_name)?;
    return Ok(data)
}
