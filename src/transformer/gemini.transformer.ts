import { LLMProvider, UnifiedChatRequest } from "../types/llm";
import { Transformer, TransformerOptions } from "../types/transformer";
import {
  buildRequestBodyWithMode,
  transformRequestOut,
  transformResponseOut,
  loadOAuthCredentials,
  isTokenExpired,
  refreshOAuthToken,
  OAuthCredentials,
} from "../utils/gemini.util";

export class GeminiTransformer implements Transformer {
  static TransformerName = "gemini";
  name = "gemini";
  endPoint = "/v1beta/models/:modelAndAction";
  logger?: any;

  private options: TransformerOptions;
  private oauthCreds: OAuthCredentials | null = null;

  constructor(options: TransformerOptions = {}) {
    this.options = options;
  }

  async transformRequestIn(
    request: UnifiedChatRequest,
    provider: LLMProvider
  ): Promise<Record<string, any>> {
    const isOAuthMode = provider.apiKey === "oauth-managed";

    if (isOAuthMode) {
      // OAuth authentication mode
      if (!this.options.project) {
        throw new Error("OAuth mode requires 'project' to be specified in transformer options");
      }

      // Load and refresh OAuth credentials if needed
      this.oauthCreds = await loadOAuthCredentials();
      if (!this.oauthCreds) {
        throw new Error("OAuth credentials not found. Please run 'gemini' CLI to authenticate first.");
      }

      if (isTokenExpired(this.oauthCreds)) {
        await refreshOAuthToken(this.options.geminiPath || "gemini", this.logger);
        this.oauthCreds = await loadOAuthCredentials();
        if (!this.oauthCreds) {
          throw new Error("Failed to refresh OAuth token");
        }
      }

      // Use internal OAuth endpoint
      const baseUrl = provider.baseUrl || "https://cloudcode-pa.googleapis.com/v1internal";

      return {
        body: buildRequestBodyWithMode(request, true, request.model, this.options.project),
        config: {
          url: new URL(
            `${baseUrl}:${request.stream ? "streamGenerateContent?alt=sse" : "generateContent"}`
          ),
          headers: {
            Authorization: `Bearer ${this.oauthCreds.access_token}`,
            "x-goog-api-key": undefined,
          },
        },
      };
    } else {
      // API key authentication mode (existing behavior)
      if (!provider.baseUrl) {
        throw new Error("API key mode requires 'baseUrl' to be specified in provider config");
      }

      return {
        body: buildRequestBodyWithMode(request, false),
        config: {
          url: new URL(
            `./${request.model}:${
              request.stream ? "streamGenerateContent?alt=sse" : "generateContent"
            }`,
            provider.baseUrl
          ),
          headers: {
            "x-goog-api-key": provider.apiKey,
            Authorization: undefined,
          },
        },
      };
    }
  }

  async transformRequestOut(request: any, context: any): Promise<UnifiedChatRequest> {
    return transformRequestOut(request);
  }

  async transformResponseOut(response: Response, context?: any): Promise<Response> {
    return transformResponseOut(response, this.name, this.logger);
  }
}
