package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"
	"os/exec"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
)

type ParameterDescriptor struct {
	Name        string
	Type        string
	Description string
	Required    bool
}

type ToolDescriptor struct {
	Name        string
	Description string
	Parameters  []ParameterDescriptor
	Execute     func(rawJsonArgs []byte) (string, error)
}

func (t *ToolDescriptor) ToChatCompletionTool() openai.ChatCompletionToolUnionParam {
	requiredParams := []string{}
	paramProps := map[string]any{}
	for _, param := range t.Parameters {
		if param.Required {
			requiredParams = append(requiredParams, param.Name)
		}
		paramProps[param.Name] = map[string]string{
			"type":        param.Type,
			"description": param.Description,
		}
	}

	return openai.ChatCompletionFunctionTool(openai.FunctionDefinitionParam{
		Name:        t.Name,
		Description: param.NewOpt(t.Description),
		Parameters: openai.FunctionParameters{
			"type":       "object",
			"required":   requiredParams,
			"properties": paramProps,
		},
	})
}

var ReadTool = ToolDescriptor{
	Name:        "Read",
	Description: "Read and return the contents of a file",
	Parameters: []ParameterDescriptor{
		{Name: "file_path", Type: "string", Description: "The path to the file to read", Required: true},
	},
	Execute: func(rawJsonArgs []byte) (string, error) {
		type argtype struct {
			FilePath string `json:"file_path"`
		}

		var arg argtype
		err := json.Unmarshal(rawJsonArgs, &arg)
		if err != nil {
			return "", err
		}

		content, err := os.ReadFile(arg.FilePath)
		if err != nil {
			return "", err
		}

		return string(content), nil
	},
}

var WriteTool = ToolDescriptor{
	Name:        "Write",
	Description: "Write content to a file",
	Parameters: []ParameterDescriptor{
		{Name: "file_path", Type: "string", Description: "The path of the file to write to", Required: true},
		{Name: "content", Type: "string", Description: "The content to write to the file", Required: true},
	},
	Execute: func(rawJsonArgs []byte) (string, error) {
		type argtype struct {
			FilePath string `json:"file_path"`
			Content  string `json:"content"`
		}

		var args argtype
		err := json.Unmarshal(rawJsonArgs, &args)
		if err != nil {
			return "", err
		}

		err = os.WriteFile(args.FilePath, []byte(args.Content), 0644)
		if err != nil {
			return "", err
		}

		return "Created the file", nil
	},
}

var BashTool = ToolDescriptor{
	Name:        "Bash",
	Description: "Execute a shell command",
	Parameters: []ParameterDescriptor{
		{Name: "command", Type: "string", Description: "The command to execute", Required: true},
	},
	Execute: func(rawJsonArgs []byte) (string, error) {
		type argtype struct {
			Command string `json:"command"`
		}

		var arg argtype
		err := json.Unmarshal(rawJsonArgs, &arg)
		if err != nil {
			return "", err
		}

		cmd := exec.Command("bash", "-c", arg.Command)
		output, err := cmd.CombinedOutput()
		if err != nil {
			return "", err
		}

		return string(output), nil
	},
}

var ToolSet = map[string]ToolDescriptor{
	ReadTool.Name:  ReadTool,
	WriteTool.Name: WriteTool,
	BashTool.Name:  BashTool,
}

func main() {
	var prompt string
	flag.StringVar(&prompt, "p", "", "Prompt to send to LLM")
	flag.Parse()

	if prompt == "" {
		panic("Prompt must not be empty")
	}

	apiKey := os.Getenv("OPENROUTER_API_KEY")
	if apiKey == "" {
		panic("Env variable OPENROUTER_API_KEY not found")
	}

	baseUrl := os.Getenv("OPENROUTER_BASE_URL")
	if baseUrl == "" {
		baseUrl = "https://openrouter.ai/api/v1"
	}

	client := openai.NewClient(option.WithAPIKey(apiKey), option.WithBaseURL(baseUrl))

	messages := []openai.ChatCompletionMessageParamUnion{
		{
			OfUser: &openai.ChatCompletionUserMessageParam{
				Content: openai.ChatCompletionUserMessageParamContentUnion{
					OfString: openai.String(prompt),
				},
			},
		},
	}

	tools := []openai.ChatCompletionToolUnionParam{}
	for _, t := range ToolSet {
		tools = append(tools, t.ToChatCompletionTool())
	}

	for {
		resp, err := client.Chat.Completions.New(context.Background(),
			openai.ChatCompletionNewParams{
				Model:    "anthropic/claude-haiku-4.5",
				Messages: messages,
				Tools:    tools},
		)
		if err != nil {
			fmt.Fprintf(os.Stderr, "error: %v\n", err)
			os.Exit(1)
		}
		if len(resp.Choices) == 0 {
			panic("No choices in response")
		}

		respMsg := resp.Choices[0].Message

		messages = append(messages, respMsg.ToParam())

		if len(respMsg.ToolCalls) == 0 {
			fmt.Print(respMsg.Content)
			break
		}

		for _, toolCall := range respMsg.ToolCalls {
			functionCall, ok := toolCall.AsAny().(openai.ChatCompletionMessageFunctionToolCall)
			if !ok {
				// TODO?
				continue
			}

			toolName := functionCall.Function.Name
			tool, prs := ToolSet[toolName]
			if !prs {
				msg := openai.ChatCompletionMessageParamUnion{OfTool: &openai.ChatCompletionToolMessageParam{
					ToolCallID: toolCall.ID,
					Content: openai.ChatCompletionToolMessageParamContentUnion{
						OfString: param.NewOpt(fmt.Sprintf("Tool %q is not supported", toolName)),
					},
				}}
				messages = append(messages, msg)
			} else {
				rawJsonArgs := toolCall.Function.Arguments
				result, err := tool.Execute([]byte(rawJsonArgs))
				var replyMsg string
				if err != nil {
					replyMsg = err.Error()
				} else {
					replyMsg = result
				}

				msg := openai.ChatCompletionMessageParamUnion{OfTool: &openai.ChatCompletionToolMessageParam{
					Content: openai.ChatCompletionToolMessageParamContentUnion{
						OfString: param.NewOpt(replyMsg),
					},
					ToolCallID: toolCall.ID,
				}}
				messages = append(messages, msg)
			}

		}
	}
}
