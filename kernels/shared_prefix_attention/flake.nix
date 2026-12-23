{
  description = "Flake for the shared-prefix-attention kernel";

  inputs = {
    kernel-builder.url = "github:huggingface/kernels";
  };

  outputs =
    {
      self,
      kernel-builder,
    }:
    kernel-builder.lib.genKernelFlakeOutputs {
      inherit self;
      path = ./.;
      # Use the qualified stack for the noarch build's import check.
      torchVersions = versions: builtins.filter (
        version: version.torchVersion == "2.11" && (version.cudaVersion or null) == "12.8"
      ) versions;
    };
}
