package main

import (
	"context"
	"encoding/json"
	"flag"
	"fmt"
	"os"

	"github.com/openai/openai-go/v3"
	"github.com/openai/openai-go/v3/option"
	"github.com/openai/openai-go/v3/packages/param"
	"github.com/openai/openai-go/v3/shared"
)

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

	tools := []openai.ChatCompletionToolUnionParam{
		openai.ChatCompletionFunctionTool(shared.FunctionDefinitionParam{
			Name:        "Read",
			Description: param.NewOpt("Read and return the contents of a file"),
			Parameters: shared.FunctionParameters{
				"type": "object",
				"properties": map[string]any{
					"file_path": map[string]string{
						"type":        "string",
						"description": "The path to the file to read",
					},
				},
				"required": []string{"file_path"},
			},
		}),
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

			var result string
			switch functionCall.Function.Name {
			case "Read":
				fileContent, err := readFile([]byte(toolCall.Function.Arguments))
				if err != nil {
					result = err.Error()
				} else {
					result = fileContent
				}
			}

			msg := openai.ChatCompletionMessageParamUnion{OfTool: &openai.ChatCompletionToolMessageParam{
				Content: openai.ChatCompletionToolMessageParamContentUnion{
					OfString: param.NewOpt(result),
				},
				ToolCallID: toolCall.ID,
			}}
			messages = append(messages, msg)
		}
	}

}

func readFile(rawJsonArg []byte) (string, error) {
	type argtype struct {
		FilePath string `json:"file_path"`
	}

	var arg argtype
	err := json.Unmarshal(rawJsonArg, &arg)
	if err != nil {
		return "", err
	}

	content, err := os.ReadFile(arg.FilePath)
	if err != nil {
		return "", err
	}

	return string(content), nil
}
