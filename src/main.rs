use std::env;

use anyhow::{Result, anyhow};
use async_openai::{Client, config::OpenAIConfig};
use clap::Parser;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

mod tools;

const DEFAULT_BASE_URL: &str = "https://openrouter.ai/api/v1";
const DEFAULT_MODEL: &str = "anthropic/claude-haiku-4.5";

const OPENROUTER_API_KEY_ENV: &str = "OPENROUTER_API_KEY";
const OPENROUTER_BASE_URL_ENV: &str = "OPENROUTER_BASE_URL";

#[derive(Parser)]
#[command(author, version, about)]
struct Args {
    #[arg(short = 'm', long)]
    model: Option<String>,
    #[arg(short = 'p', long)]
    prompt: String,
}

// Session state that gets sent to the model on each request
#[derive(Deserialize, Serialize)]
pub struct Session {
    messages: Vec<Value>,
    tools: Vec<Value>,
    model: String,
}

impl Default for Session {
    fn default() -> Self {
        Self::new()
    }
}

impl Session {
    /// Creates an empty session with the default model
    pub fn new() -> Self {
        Self::new_with_model(DEFAULT_MODEL)
    }

    /// Creates an empty session with the specified model
    pub fn new_with_model(model: &str) -> Self {
        Self {
            messages: Vec::new(),
            tools: Vec::new(),
            model: String::from(model),
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    let args = Args::parse();

    let base_url =
        env::var(OPENROUTER_BASE_URL_ENV).unwrap_or_else(|_| DEFAULT_BASE_URL.to_string());

    let api_key = env::var(OPENROUTER_API_KEY_ENV).map_err(|_| {
        anyhow!(
            "{} environment variable is not set.",
            OPENROUTER_API_KEY_ENV
        )
    })?;

    let config = OpenAIConfig::new()
        .with_api_base(base_url)
        .with_api_key(api_key);

    let client = Client::with_config(config);

    run_agent_loop(&client, args.prompt, args.model).await?;

    Ok(())
}

enum Control {
    Stop,
    Continue,
}

async fn run_agent_loop<C: async_openai::config::Config>(
    client: &Client<C>,
    initial_prompt: String,
    model: Option<String>,
) -> Result<()> {
    let mut session = {
        if let Some(model) = model {
            Session::new_with_model(&model)
        } else {
            Session::new()
        }
    };
    session
        .messages
        .push(json!({"role": "user", "content": initial_prompt}));
    session.tools = tools::get_tool_definitions();

    loop {
        let response = send_chat_request(client, &session).await?;
        match handle_response(&response, &mut session)? {
            Control::Stop => break,
            Control::Continue => continue,
        }
    }
    Ok(())
}

async fn send_chat_request<C: async_openai::config::Config>(
    client: &Client<C>,
    session: &Session,
) -> Result<Value> {
    let payload = serde_json::to_value(session)?;
    let response = client.chat().create_byot(&payload).await?;
    Ok(response)
}

fn handle_response(response: &Value, session: &mut Session) -> Result<Control> {
    let choice = &response["choices"][0];
    let finish_reason = choice["finish_reason"]
        .as_str()
        .ok_or_else(|| anyhow!("no finish_reason"))?;

    match finish_reason {
        "stop" => {
            if let Some(content) = choice["message"]["content"].as_str()
                && !content.is_empty()
            {
                println!("{}", content);
            }
            Ok(Control::Stop)
        }
        "tool_calls" => {
            let message = &choice["message"];
            session.messages.push(message.clone());

            let tool_calls = message["tool_calls"]
                .as_array()
                .ok_or_else(|| anyhow!("no tool_calls array"))?;
            for tool_call in tool_calls {
                let id = tool_call["id"]
                    .as_str()
                    .ok_or_else(|| anyhow!("no tool_call id"))?;
                let func = &tool_call["function"];
                let name = func["name"]
                    .as_str()
                    .ok_or_else(|| anyhow!("no function name"))?;
                let args_str = func["arguments"]
                    .as_str()
                    .ok_or_else(|| anyhow!("no arguments string"))?;
                let args: Value = serde_json::from_str(args_str)?;

                let output = tools::execute_tool(name, args)?;
                session.messages.push(json!({
                    "role": "tool",
                    "tool_call_id": id,
                    "content": output
                }));
            }
            Ok(Control::Continue)
        }
        other => Err(anyhow!("unexpected finish_reason: {}", other)),
    }
}
