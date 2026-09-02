terraform {
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 6.0"
    }
  }

  required_version = ">= 1.6.0"
}

provider "aws" {
  region = "ap-south-1"

  default_tags {
    tags = {
      Project     = "FinQ"
      Environment = "demo"
      ManagedBy   = "Terraform"
    }
  }
}
