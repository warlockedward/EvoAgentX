
import React, { useState } from 'react';
import { Box, Button, Modal, Textarea, useToast } from '@chakra-ui/react';
import { useTranslation } from 'next-i18next';

// This is a conceptual integration component for FastGPT's Flow Editor
// Place this in: projects/app/src/pages/app/detail/components/Flow/Header.tsx or similar

const AIGenerateButton = ({ onWorkflowGenerated }) => {
  const { t } = useTranslation();
  const [isOpen, setIsOpen] = useState(false);
  const [prompt, setPrompt] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const toast = useToast();

  const handleGenerate = async () => {
    if (!prompt.trim()) return;
    
    setIsLoading(true);
    try {
      // Assuming /api/system/evo/generate is a FastGPT proxy to Evo-Service
      // Or call Evo-Service directly if CORS allows
      const response = await fetch('/api/system/evo/generate', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ 
          prompt,
          available_tools: [] // Ideally fetch this from FastGPT's plugin registry
        })
      });
      
      if (!response.ok) throw new Error('Generation failed');
      
      const data = await response.json();
      
      // data.fastgpt_json contains the nodes and edges from EvoToFastGPTAdapter
      if (onWorkflowGenerated) {
        onWorkflowGenerated(data.fastgpt_json);
      }
      
      setIsOpen(false);
      toast({ status: 'success', title: t('Workflow Generated Successfully') });
      
    } catch (error) {
      toast({ status: 'error', title: error.message });
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <>
      <Button 
        variant="outline" 
        leftIcon={<Box as="span">✨</Box>}
        onClick={() => setIsOpen(true)}
      >
        {t('AI Generate')}
      </Button>

      <Modal isOpen={isOpen} onClose={() => setIsOpen(false)} title={t('Describe Your Workflow')}>
        <Box p={4}>
          <Textarea 
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="E.g. Search for latest AI news and write a summary report..."
            rows={5}
            mb={4}
          />
          <Button 
            width="full" 
            isLoading={isLoading} 
            colorScheme="blue"
            onClick={handleGenerate}
          >
            {t('Generate')}
          </Button>
        </Box>
      </Modal>
    </>
  );
};

export default AIGenerateButton;
