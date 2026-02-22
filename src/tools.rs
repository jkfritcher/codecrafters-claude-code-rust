use anyhow::{Context, Result, anyhow};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, process};

pub trait Tool {
    const NAME: &'static str;
    const DESCRIPTION: &'static str;

    fn parameters_schema() -> Value;

    fn execute(arguments: Value) -> Result<String>;

    fn to_function_definition() -> Value {
        json!({
            "type": "function",
            "function": {
                "name": Self::NAME,
                "description": Self::DESCRIPTION,
                "parameters": Self::parameters_schema(),
            }
        })
    }
}

// Argument structs
#[derive(Deserialize)]
struct ReadFileArgs {
    file_name: String,
}

#[derive(Deserialize)]
struct WriteFileArgs {
    file_name: String,
    content: String,
}

#[derive(Deserialize)]
struct ShellCmdArgs {
    command: String,
}

// Tool implementations
pub struct ReadFileTool;
impl Tool for ReadFileTool {
    const NAME: &'static str = "ReadFile";
    const DESCRIPTION: &'static str = "Reads the contents of the named file";

    fn parameters_schema() -> Value {
        json!({
            "type": "object",
            "required": ["file_name"],
            "properties": {
                "file_name": {
                    "type": "string",
                    "description": "Name of the file to read the contents of"
                }
            }
        })
    }

    fn execute(arguments: Value) -> Result<String> {
        let args: ReadFileArgs = serde_json::from_value(arguments)?;
        read_file(&args.file_name)
    }
}

pub struct WriteFileTool;
impl Tool for WriteFileTool {
    const NAME: &'static str = "WriteFile";
    const DESCRIPTION: &'static str = "Writes the provided content into the named file";

    fn parameters_schema() -> Value {
        json!({
            "type": "object",
            "required": ["file_name", "content"],
            "properties": {
                "file_name": { "type": "string", "description": "Name of the file to write to" },
                "content":   { "type": "string", "description": "The content to write to the file" }
            }
        })
    }

    fn execute(arguments: Value) -> Result<String> {
        let args: WriteFileArgs = serde_json::from_value(arguments)?;
        write_file(&args.file_name, &args.content)?;
        Ok(String::new()) // matches your original empty response
    }
}

pub struct ShellCmdTool;
impl Tool for ShellCmdTool {
    const NAME: &'static str = "ShellCmd";
    const DESCRIPTION: &'static str = "Executes the specified command in a shell";

    fn parameters_schema() -> Value {
        json!({
            "type": "object",
            "required": ["command"],
            "properties": {
                "command": {
                    "type": "string",
                    "description": "The command to execute"
                }
            }
        })
    }

    fn execute(arguments: Value) -> Result<String> {
        let args: ShellCmdArgs = serde_json::from_value(arguments)?;
        exec_shell_cmd(&args.command)
    }
}

// Registry
pub fn get_tool_definitions() -> Vec<Value> {
    vec![
        ReadFileTool::to_function_definition(),
        WriteFileTool::to_function_definition(),
        ShellCmdTool::to_function_definition(),
    ]
}

pub fn execute_tool(name: &str, arguments: Value) -> Result<String> {
    match name {
        ReadFileTool::NAME => ReadFileTool::execute(arguments),
        WriteFileTool::NAME => WriteFileTool::execute(arguments),
        ShellCmdTool::NAME => ShellCmdTool::execute(arguments),
        _ => Err(anyhow!("Unknown tool: {}", name)),
    }
}

// Helpers
fn read_file(file_name: &str) -> Result<String> {
    let content = std::fs::read_to_string(file_name)
        .with_context(|| format!("Failed to read from file {}", file_name))?;
    Ok(content)
}

fn write_file(file_name: &str, data: &str) -> Result<()> {
    let mut file = OpenOptions::new()
        .create(true)
        .truncate(true)
        .write(true)
        .open(file_name)?;
    file.write_all(data.as_bytes())
        .with_context(|| format!("Failed to write to file {}", file_name))?;
    Ok(())
}

fn exec_shell_cmd(cmd: &str) -> Result<String> {
    let output = process::Command::new("bash")
        .arg("-c")
        .arg(cmd)
        .output()
        .with_context(|| format!("Failed to execute command '{}'", cmd))?;
    let content = String::from_utf8(output.stdout).context("UTF-8 validation")?;
    Ok(content)
}
